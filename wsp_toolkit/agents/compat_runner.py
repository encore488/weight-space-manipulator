"""Run WSP challenges with any model behind an OpenAI-compatible chat API: OpenAI, Google Gemini, OpenRouter
(most other hosted models), Ollama (local open-weight models), or any compatible endpoint (vLLM, LM Studio, …).

    pip install "wsp-toolkit[agent]"
    export OPENAI_API_KEY=...       wsp agent run fix-the-copier --model gpt-5 --provider openai
    export GEMINI_API_KEY=...       wsp agent run fix-the-copier --model gemini-3-pro --provider google
    export OPENROUTER_API_KEY=...   wsp agent run fix-the-copier --model qwen/qwen3-coder --provider openrouter
    ollama pull qwen3:8b            wsp agent run fix-the-copier --model qwen3:8b --provider ollama

The model gets the same tools, brief, budgets, limits and transcript as the Claude runner (harness
"wsp-agent-runner"), so its runs are comparable on the leaderboard. The provider is recorded with each run.

Cost: OpenRouter reports what each request cost; Ollama is free; for OpenAI, Google and custom endpoints pass
`--price IN,OUT` (USD per million tokens) to enable the `--max-cost` cap. Without a price the run is capped by
`--max-turns` only.
"""

from __future__ import annotations

import json
import os
from typing import Any

from .api_runner import NEAR_LIMIT, NUDGE, SYSTEM, RunSession

PROVIDERS: dict[str, dict] = {
    "openai": {"base_url": "https://api.openai.com/v1", "key_env": "OPENAI_API_KEY"},
    "google": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "key_env": "GEMINI_API_KEY"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY"},
    "ollama": {"base_url": "http://localhost:11434/v1", "key_env": None},
    "custom": {"base_url": None, "key_env": None},
}


def infer_provider(model: str) -> str | None:
    """Best guess from the model ID; `--provider` always wins."""
    m = model.lower()
    if m.startswith("claude"):
        return "anthropic"
    if m.startswith(("gpt-", "chatgpt", "o1", "o3", "o4", "o5")):
        return "openai"
    if m.startswith("gemini"):
        return "google"
    if "/" in m:
        return "openrouter"
    return None


def _clean_schema(schema: Any, provider: str) -> Any:
    """Drop schema keys some providers reject. Gemini's compatible endpoint is the strictest: it takes no
    `additionalProperties`, and an optional parameter becomes its plain type rather than `anyOf [type, null]`."""
    if isinstance(schema, list):
        return [_clean_schema(x, provider) for x in schema]
    if not isinstance(schema, dict):
        return schema
    drop = {"$schema", "title"} | ({"additionalProperties", "default"} if provider == "google" else set())
    out = {k: _clean_schema(v, provider) for k, v in schema.items() if k not in drop}
    if provider == "google" and "anyOf" in out:
        options = [o for o in out["anyOf"] if not (isinstance(o, dict) and o.get("type") == "null")]
        if len(options) == 1:
            rest = {k: v for k, v in out.items() if k != "anyOf"}
            out = {**options[0], **rest}
    return out


def chat_tools(tools: list[dict], provider: str) -> list[dict]:
    """The runner's tool definitions in the Chat Completions `tools` format."""
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"][:1024],
                                              "parameters": _clean_schema(t["input_schema"], provider)}}
            for t in tools]


def make_client(provider: str, base_url: str | None = None, api_key_env: str | None = None):
    try:
        from openai import OpenAI
    except ImportError as e:
        raise SystemExit('this provider needs the OpenAI SDK: pip install "wsp-toolkit[agent]"') from e
    preset = PROVIDERS[provider]
    url = base_url or preset["base_url"]
    if not url:
        raise SystemExit("--provider custom needs --base-url (an OpenAI-compatible endpoint ending in /v1)")
    env = api_key_env or preset["key_env"]
    key = os.environ.get(env) if env else None
    if provider == "google" and not key:
        key = os.environ.get("GOOGLE_API_KEY")
    if env and not key and provider != "custom":
        raise SystemExit(f"set {env} to your {provider} API key (or pass --api-key-env NAME)")
    return OpenAI(base_url=url, api_key=key or "not-needed")


def run(tk, challenge_id: str, model: str, provider: str, client=None, base_url: str | None = None,
        api_key_env: str | None = None, effort: str | None = None, max_turns: int = 80, max_cost: float = 20.0,
        price: tuple[float, float] | None = None, label: str | None = None, verbose: bool = True,
        seed: int | None = None) -> dict:
    """Run one challenge through an OpenAI-compatible chat API. Mirrors api_runner.run."""
    if client is None:
        client = make_client(provider, base_url, api_key_env)
    rs = RunSession(tk, challenge_id, model, label or f"api runner: {provider}/{model}", seed, provider, verbose)
    tools = chat_tools(rs.tools, provider)
    messages: list[dict] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": rs.brief_text()}]
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
    reported_cost = 0.0

    def cost() -> float | None:
        if provider == "ollama":
            return 0.0
        if provider == "openrouter" and reported_cost:
            return reported_cost
        if price:
            return (usage["prompt_tokens"] * price[0] + usage["completion_tokens"] * price[1]) / 1e6
        return None

    if verbose and cost() is None and provider != "openrouter":
        print(f"note: no price for {model}; --max-cost is off (pass --price IN,OUT to enable it). "
              f"--max-turns {max_turns} still applies.", flush=True)
    stop = "max_turns"
    warned = nudged = False
    turn = 0
    while turn < max_turns:
        turn += 1
        kwargs: dict = {"model": model, "messages": messages, "tools": tools}
        if effort and provider in ("openai", "openrouter"):
            kwargs["reasoning_effort"] = effort
        if provider == "openrouter":
            kwargs["extra_body"] = {"usage": {"include": True}}
        response = client.chat.completions.create(**kwargs)
        u = getattr(response, "usage", None)
        if u is not None:
            usage["prompt_tokens"] += int(getattr(u, "prompt_tokens", 0) or 0)
            usage["completion_tokens"] += int(getattr(u, "completion_tokens", 0) or 0)
            details = getattr(u, "prompt_tokens_details", None)
            usage["cached_tokens"] += int(getattr(details, "cached_tokens", 0) or 0) if details else 0
            reported_cost += float(getattr(u, "cost", 0) or 0)
        choice = response.choices[0]
        msg = choice.message
        reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None)
        if isinstance(reasoning, str):
            rs.said("thinking", reasoning, turn)
        rs.said("text", msg.content or "", turn)
        calls = list(msg.tool_calls or [])
        assistant: dict = {"role": "assistant", "content": msg.content or ""}
        if calls:
            assistant["tool_calls"] = [{"id": c.id, "type": "function",
                                        "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                       for c in calls]
        messages.append(assistant)
        if choice.finish_reason == "content_filter":
            stop = "refusal"
            break
        if not calls:
            if rs.submitted is None and not nudged and turn < max_turns:
                nudged = True
                messages.append({"role": "user", "content": NUDGE})
                continue
            stop = "end_turn"
            break
        for c in calls:
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError as e:
                args = None
                content = json.dumps({"INVALID_JSON": (c.function.arguments or "")[:2000], "why": str(e)})
                rs.note({"turn": turn, "type": "tool_result", "name": c.function.name, "is_error": True,
                         "chars": len(content)})
            if args is not None:
                content, _ = rs.call_tool(c.function.name, args, turn)
            messages.append({"role": "tool", "tool_call_id": c.id, "content": content})
        if rs.submitted is not None:
            stop = "submitted"
            break
        c_now = cost()
        if not warned and ((c_now is not None and c_now > 0.8 * max_cost) or turn >= max_turns - 3):
            warned = True
            messages.append({"role": "user", "content": NEAR_LIMIT})
        if c_now is not None and c_now > max_cost:
            stop = "max_cost"
            break
    return rs.finish(turn, stop, usage, cost())

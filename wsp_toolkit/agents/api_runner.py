"""Benchmark a model on a WSP challenge through its API: Claude here; other providers in compat_runner.py.

    pip install anthropic
    export ANTHROPIC_API_KEY=...          # or `ant auth login`
    wsp agent run fix-the-copier --model claude-fable-5-2

The model gets ONLY the toolkit's tools (no shell, no files), so these runs are the comparable ones on the
challenge leaderboard (harness "wsp-agent-runner"). The server is locked to the challenge's models.

Loop: manual tool-use loop over streaming Messages requests (append-only history, so preserved thinking works),
eager input streaming with client-side schema validation, automatic prompt caching, server-side refusal fallback
on models that support it, and hard limits on turns and estimated cost.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

# Tools the model does not get: the runner opens the challenge itself, and the model must not open other models
# or write to the zoo leaderboard.
EXCLUDED_TOOLS = {"workspace_open", "session_start", "challenge_start", "challenge_list", "challenge_scores",
                  "zoo_list_tasks", "zoo_submit", "zoo_scores",
                  "narrate"}  # the runner already shows the model's text and thinking as live captions

# Models that accept server-side refusal fallbacks (`fallbacks: "default"`).
FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-mythos-5-2", "claude-mythos-5-1",
                   "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# $ per million tokens: (input, output, cache read). Cache writes are estimated at 1.25x input. Estimates only.
PRICES = {"claude-fable-5-2": (8.0, 40.0, 0.20), "claude-mythos-5-2": (8.0, 40.0, 0.20),
          "claude-fable-5-1": (10.0, 50.0, 1.0), "claude-fable-5": (10.0, 50.0, 1.0),
          "claude-opus-5-5": (4.0, 20.0, 0.20), "claude-opus-5": (5.0, 25.0, 0.5),
          "claude-opus-4-8": (5.0, 25.0, 0.5), "claude-sonnet-5-5": (2.0, 10.0, 0.10),
          "claude-sonnet-5": (2.0, 10.0, 0.2), "claude-haiku-5-5": (0.10, 0.50, 0.01)}

SYSTEM = """You are an AI agent doing weight-space programming: you read, probe and edit the weights of small \
neural networks directly, through the WSP Toolkit's tools. Weight tools are free; forward passes are budgeted per \
session; some tools are unavailable at lower access levels. Tool results are JSON; very large results come back as \
a handle you can page with result_page. Edits must go through edit_apply with a rationale; you can revert them.

You are being evaluated on a challenge. Work it out from the evidence the tools give you, then call \
challenge_submit exactly once with your answer. Your final message should briefly say what you found."""


def tool_definitions(tk) -> list[dict]:
    """The same JSON schemas the MCP server advertises, minus excluded tools, for the Messages API."""
    import anyio

    from ..mcp_server.server import build_server

    server = build_server(tk)
    tools = anyio.run(server.list_tools)
    out = []
    for t in tools:
        if t.name in EXCLUDED_TOOLS:
            continue
        out.append({"name": t.name, "description": t.description or t.name, "input_schema": t.input_schema,
                    "eager_input_streaming": True})
    return out


def _valid(args: Any, schema: dict) -> str | None:
    import jsonschema

    if not isinstance(args, dict):
        return "tool input is not an object"
    try:
        jsonschema.validate(args, schema)
    except jsonschema.ValidationError as e:
        return e.message
    return None


def _cost(model: str, u: dict) -> float | None:
    p = PRICES.get(model)
    if not p:
        return None
    pin, pout, pread = p
    return (u["input_tokens"] * pin + u["cache_creation_input_tokens"] * pin * 1.25 +
            u["cache_read_input_tokens"] * pread + u["output_tokens"] * pout) / 1e6


def _block_dict(b) -> dict:
    t = getattr(b, "type", None)
    if t == "text":
        return {"type": "text", "text": b.text}
    if t == "thinking":
        return {"type": "thinking", "summary": getattr(b, "thinking", "")}
    if t == "tool_use":
        return {"type": "tool_use", "name": b.name, "input": b.input}
    return {"type": str(t)}


class RunSession:
    """Bookkeeping shared by every provider's loop: the locked challenge start, the JSONL transcript, live captions
    for the Arena, schema-checked tool calls, and the final scoring and usage record."""

    def __init__(self, tk, challenge_id: str, model: str, label: str | None, seed: int | None,
                 provider: str = "anthropic", verbose: bool = True):
        from ..mcp_server.server import lock_to_challenge

        lock_to_challenge(tk, challenge_id)
        self.tk, self.challenge_id, self.model, self.provider, self.verbose = tk, challenge_id, model, provider, verbose
        self.start = tk.challenges.start(challenge_id, model, "wsp-agent-runner", label or f"api runner: {model}",
                                         "agent", seed)
        self.run_id = self.start["run_id"]
        self.note_sid = (self.start.get("sessions") or [{}])[0].get("session_id")
        self.tools = tool_definitions(tk)
        self.schemas = {t["name"]: t["input_schema"] for t in self.tools}
        self.log_path = tk.cfg.subdir("agent_runs") / f"{self.run_id}.jsonl"
        self._log = self.log_path.open("a")
        self.submitted: dict | None = None
        self.note({"type": "start", "challenge": challenge_id, "model": model, "provider": provider,
                   "run_id": self.run_id})

    def brief_text(self) -> str:
        brief = {k: self.start[k] for k in ("run_id", "challenge", "seed", "title", "brief", "parameters",
                                            "access_level", "budget_per_session", "sessions", "answer_format",
                                            "rules")}
        return "Challenge:\n" + json.dumps(brief, indent=1)

    def note(self, entry: dict) -> None:
        self._log.write(json.dumps({"t": round(time.time(), 2), **entry}, default=str) + "\n")
        self._log.flush()

    def said(self, kind: str, text: str, turn: int) -> None:
        """The model's visible text or thinking summary: transcript, a live caption, and the console."""
        text = str(text or "").strip()
        if not text:
            return
        self.note({"turn": turn, "type": kind, **({"text": text} if kind == "text" else {"summary": text})})
        if self.note_sid:
            self.tk.store.log_event(session_id=self.note_sid, actor="agent", kind="note", tool=kind,
                                    result_summary=text)
        if self.verbose and kind == "text":
            print(f"\n[{self.model}] {text}\n", flush=True)

    def call_tool(self, name: str, args: Any, turn: int) -> tuple[str, bool]:
        """Validate the arguments against the tool's schema, run it, and return (result JSON, is_error)."""
        if self.verbose:
            print(f"  -> {name}({json.dumps(args, default=str)[:160]})", flush=True)
        self.note({"turn": turn, "type": "tool_use", "name": name, "input": args})
        err = _valid(args, self.schemas.get(name, {"type": "object"})) if name in self.schemas else \
            f"unknown tool {name!r}"
        if err:
            content, is_error = json.dumps({"INVALID_JSON": json.dumps(args, default=str), "why": err}), True
        else:
            r = self.tk.call(name, dict(args), actor="agent")
            is_error = isinstance(r, dict) and "error" in r
            content = json.dumps(r, default=str)
            if name == "challenge_submit" and not is_error:
                self.submitted = r
        self.note({"turn": turn, "type": "tool_result", "name": name, "is_error": is_error, "chars": len(content)})
        return content, is_error

    def finish(self, turn: int, stop: str, api_usage: dict, cost: float | None) -> dict:
        submitted = self.submitted
        if submitted is None:  # limits hit: score whatever state the run is in (empty answer)
            submitted = self.tk.challenges.submit(self.run_id, {})
            submitted["auto_submitted"] = True
        est = round(cost, 3) if cost is not None else None
        self.tk.store.execute("UPDATE challenge_runs SET usage_json=? WHERE id=?",
                              (json.dumps({**(submitted.get("usage") or {}), "api_usage": api_usage,
                                           "provider": self.provider, "estimated_cost_usd": est,
                                           "turns": turn, "stop": stop}), self.run_id))
        result = {"run_id": self.run_id, "challenge": self.challenge_id, "seed": self.start["seed"],
                  "model": self.model, "provider": self.provider, "score": submitted.get("score"),
                  "detail": submitted.get("detail"), "auto_submitted": submitted.get("auto_submitted", False),
                  "turns": turn, "stop": stop, "api_usage": api_usage, "estimated_cost_usd": est,
                  "transcript": str(self.log_path)}
        self.note({"type": "end", **result})
        self._log.close()
        return result


NEAR_LIMIT = ("Runner note: you are close to the turn/cost limit for this run. Submit your answer with "
              "challenge_submit within the next turn or two.")
NUDGE = "You have not called challenge_submit yet. Submit your answer now (once)."


def run(tk, challenge_id: str, model: str, client=None, effort: str | None = "high", thinking: str = "summarized",
        max_turns: int = 80, max_cost: float = 20.0, max_tokens: int = 64000, label: str | None = None,
        verbose: bool = True, seed: int | None = None) -> dict:
    """Run one challenge with a Claude model through the Anthropic Messages API."""
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    rs = RunSession(tk, challenge_id, model, label, seed, "anthropic", verbose)
    messages: list[dict] = [{"role": "user", "content": rs.brief_text()}]
    kwargs: dict = {"model": model, "max_tokens": max_tokens, "system": SYSTEM, "tools": rs.tools,
                    "cache_control": {"type": "ephemeral"}}
    if effort:
        kwargs["output_config"] = {"effort": effort}
    if thinking == "summarized":
        kwargs["thinking"] = {"type": "adaptive", "display": "summarized"}
    if model in FALLBACK_MODELS:
        kwargs["betas"] = [FALLBACK_BETA]
        kwargs["fallbacks"] = "default"
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    stop = "max_turns"
    json_retries = 0
    warned = nudged = False
    turn = 0
    while turn < max_turns:
        turn += 1
        try:
            with client.beta.messages.stream(messages=messages, **kwargs) as stream:
                for _event in stream:
                    pass
                response = stream.get_final_message()
            json_retries = 0
        except ValueError:
            # JSON the SDK could not parse at all (eager input streaming): no tool_use id to answer, re-issue
            json_retries += 1
            if json_retries > 2:
                stop = "unparseable_tool_input"
                break
            turn -= 1
            continue
        for k in usage:
            usage[k] += int(getattr(response.usage, k, 0) or 0)
        for b in response.content:
            d = _block_dict(b)
            if d["type"] == "text":
                rs.said("text", d["text"], turn)
            elif d["type"] == "thinking":
                rs.said("thinking", d["summary"], turn)
            elif d["type"] != "tool_use":
                rs.note({"turn": turn, **d})

        if response.stop_reason == "pause_turn":
            messages.append({"role": "assistant", "content": response.content})
            continue
        tool_uses = [b for b in response.content if b.type == "tool_use"]
        if response.stop_reason == "refusal":
            stop = "refusal"
            break
        if response.stop_reason == "max_tokens" and tool_uses:
            stop = "max_tokens"
            break
        messages.append({"role": "assistant", "content": response.content})
        if not tool_uses:
            if rs.submitted is None and not nudged and turn < max_turns:
                nudged = True
                messages.append({"role": "user", "content": NUDGE})
                continue
            stop = "end_turn"
            break
        results = []
        for b in tool_uses:
            content, is_error = rs.call_tool(b.name, b.input, turn)
            results.append({"type": "tool_result", "tool_use_id": b.id, "content": content,
                            **({"is_error": True} if is_error else {})})
        cost = _cost(model, usage)
        if rs.submitted is not None:
            messages.append({"role": "user", "content": results})
            stop = "submitted"
            break
        if not warned and ((cost is not None and cost > 0.8 * max_cost) or turn >= max_turns - 3):
            warned = True
            results.append({"type": "text", "text": NEAR_LIMIT})
        messages.append({"role": "user", "content": results})
        if cost is not None and cost > max_cost:
            stop = "max_cost"
            break
    return rs.finish(turn, stop, usage, _cost(model, usage))


def main(argv: list[str]) -> None:
    import argparse

    from ..core.challenges import CHALLENGES
    from ..core.service import Toolkit
    from . import compat_runner

    ap = argparse.ArgumentParser(prog="wsp agent run", description=__doc__ + "\n" + compat_runner.__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "bench"])
    ap.add_argument("challenge", nargs="?", choices=sorted(CHALLENGES), help="(run only)")
    ap.add_argument("--seed", type=int, help="instance seed (default: random)")
    ap.add_argument("--model", default="claude-fable-5-2")
    ap.add_argument("--provider", choices=["anthropic", *compat_runner.PROVIDERS],
                    help="default: guessed from --model (claude-* anthropic, gpt-*/o* openai, gemini-* google, "
                         "vendor/model openrouter)")
    ap.add_argument("--base-url", help="(custom/ollama) an OpenAI-compatible endpoint, e.g. http://host:8000/v1")
    ap.add_argument("--api-key-env", help="name of the environment variable that holds the API key")
    ap.add_argument("--price", help="IN,OUT: USD per million input/output tokens, to enable --max-cost for "
                                    "providers that don't report cost (e.g. --price 1.25,10)")
    ap.add_argument("--effort", default=None, help="anthropic: low|medium|high|xhigh|max (default high); "
                                                   "openai/openrouter: reasoning_effort; 'none' to omit")
    ap.add_argument("--thinking", default="summarized", choices=["summarized", "omit"], help="(anthropic)")
    ap.add_argument("--max-turns", type=int, default=80)
    ap.add_argument("--max-cost", type=float, default=20.0, help="stop when the estimated cost exceeds this (USD)")
    ap.add_argument("--runs", type=int, default=1, help="repeat each challenge N times")
    a = ap.parse_args(argv)
    provider = a.provider or compat_runner.infer_provider(a.model)
    if provider is None:
        raise SystemExit(f"can't tell which provider serves {a.model!r}: pass --provider "
                         f"(anthropic, {', '.join(compat_runner.PROVIDERS)})")
    price = None
    if a.price:
        try:
            pin, pout = (float(x) for x in a.price.split(","))
            price = (pin, pout)
        except ValueError as e:
            raise SystemExit("--price takes two numbers: IN,OUT (USD per million tokens)") from e
    effort = None if a.effort == "none" else a.effort
    if a.cmd == "run" and not a.challenge:
        raise SystemExit("usage: wsp agent run <challenge> --model ...   (or: wsp bench run --model ...)")
    if provider == "anthropic":
        try:
            import anthropic
        except ImportError as e:
            raise SystemExit('the Claude runner needs the Anthropic SDK: pip install "wsp-toolkit[agent]"') from e

        def one(cid, i):
            try:
                return run(tk, cid, a.model, effort=effort or "high", thinking=a.thinking, max_turns=a.max_turns,
                           max_cost=a.max_cost, label=f"api runner: {a.model} #{i + 1}", seed=a.seed)
            except anthropic.AuthenticationError as e:
                raise SystemExit("Anthropic API authentication failed: set ANTHROPIC_API_KEY or run "
                                 "`ant auth login`") from e
            except anthropic.NotFoundError as e:
                raise SystemExit(f"model {a.model!r} was not found for your API key: {e.message}") from e
            except anthropic.APIStatusError as e:
                raise SystemExit(f"Anthropic API error {e.status_code}: {e.message}") from e
    else:
        client = compat_runner.make_client(provider, a.base_url, a.api_key_env)

        def one(cid, i):
            try:
                return compat_runner.run(tk, cid, a.model, provider, client=client, effort=effort,
                                         max_turns=a.max_turns, max_cost=a.max_cost, price=price,
                                         label=f"api runner: {provider}/{a.model} #{i + 1}", seed=a.seed)
            except Exception as e:  # the SDK's error types vary by provider; report them plainly
                status = getattr(e, "status_code", None)
                if status is None and type(e).__module__.split(".")[0] != "openai":
                    raise
                raise SystemExit(f"{provider} API error{f' {status}' if status else ''}: "
                                 f"{getattr(e, 'message', e)}") from e

    tk = Toolkit()
    plan = [(a.challenge, i) for i in range(a.runs)] if a.cmd == "run" else \
        [(c, i) for c in CHALLENGES for i in range(a.runs)]
    results = []
    for cid, i in plan:
        r = one(cid, i)
        results.append(r)
        print(json.dumps({k: r[k] for k in ("challenge", "seed", "run_id", "score", "turns", "stop",
                                            "estimated_cost_usd")}), flush=True)
    print(f"\nmean score over {len(results)} run(s): {sum(r['score'] or 0 for r in results) / len(results):.3f}")
    costs = [r["estimated_cost_usd"] for r in results if r["estimated_cost_usd"] is not None]
    print(f"estimated API cost: ${sum(costs):.2f}" if costs else "estimated API cost: unknown (no price for this model)")
    print(f"next: wsp leaderboard export --model {a.model} --by <your GitHub handle>   (then submit it on the site)")


_ = Path

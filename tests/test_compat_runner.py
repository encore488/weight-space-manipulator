"""The OpenAI-compatible runner (OpenAI, Gemini, OpenRouter, Ollama), driven by a scripted fake client."""

import json
from types import SimpleNamespace as NS

import pytest

from wsp_toolkit.agents import compat_runner
from wsp_toolkit.core.arena import build_timeline


def _call(i, name, args):
    raw = args if isinstance(args, str) else json.dumps(args)
    return NS(id=f"call_{i}", type="function", function=NS(name=name, arguments=raw))


def _resp(content=None, calls=None, finish="tool_calls", usage=(1000, 200), cost=None, reasoning=None):
    msg = NS(content=content, tool_calls=calls, reasoning=reasoning)
    u = NS(prompt_tokens=usage[0], completion_tokens=usage[1], prompt_tokens_details=NS(cached_tokens=0),
           **({"cost": cost} if cost is not None else {}))
    return NS(choices=[NS(message=msg, finish_reason=finish)], usage=u)


class FakeChat:
    """Plays a script of responses; each step may be a function of the request (to read the brief)."""

    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        self.calls.append(json.loads(json.dumps(kw, default=str)))
        step = self.script.pop(0)
        return step(kw) if callable(step) else step


def _brief(kw):
    return json.loads(kw["messages"][1]["content"].split("\n", 1)[1])


def _oracle(tk, seed):
    t = tk.challenges.instance("fix-the-copier", seed)["truth"]
    return [{"op": "scale", "tensor": f"blocks.{h.split('.')[0]}.attn.o_proj.weight", "head": int(h.split(".")[1]),
             "factor": 1 / f} for h, f in t["factors"].items()]


def test_openai_compatible_run_end_to_end(tk):
    def edit(kw):
        b = _brief(kw)
        sid = b["sessions"][0]["session_id"]
        return _resp("Layer-1 output norms look shrunk; rescaling.", [
            _call(2, "edit_apply", {"session_id": sid, "rationale": "undo the damage",
                                    "operations": _oracle(tk, b["seed"])}),
            _call(3, "tensor_stats", "{not json")])

    script = [
        lambda kw: _resp(None, [_call(1, "tensor_stats", {"session_id": _brief(kw)["sessions"][0]["session_id"],
                                                          "tensor": "blocks.1.attn.o_proj.weight"})],
                         reasoning="Check the head norms first."),
        edit,
        lambda kw: _resp("Done.", [_call(4, "challenge_submit", {"run_id": _brief(kw)["run_id"], "answer": {}})]),
    ]
    fc = FakeChat(script)
    res = compat_runner.run(tk, "fix-the-copier", "gpt-test", "openai", client=fc, price=(2.0, 8.0), verbose=False)
    assert res["stop"] == "submitted" and res["score"] > 0.9 and res["provider"] == "openai"
    # cost from --price: 3 requests x (1000 in, 200 out)
    assert res["estimated_cost_usd"] == pytest.approx((3000 * 2 + 600 * 8) / 1e6, abs=1e-3)
    req = fc.calls[0]
    assert req["messages"][0]["role"] == "system" and req["model"] == "gpt-test"
    names = {t["function"]["name"] for t in req["tools"]}
    assert "challenge_submit" in names and "workspace_open" not in names and "narrate" not in names
    # the malformed arguments were answered with an error result, linked to their call id
    tool_msgs = [m for m in fc.calls[2]["messages"] if m["role"] == "tool"]
    bad = next(m for m in tool_msgs if m["tool_call_id"] == "call_3")
    assert "INVALID_JSON" in bad["content"]
    # history is append-only
    assert fc.calls[2]["messages"][:len(fc.calls[1]["messages"])] == fc.calls[1]["messages"]
    row = tk.challenges.runs("fix-the-copier")[0]
    assert row["harness"] == "wsp-agent-runner" and row["locked"] == 1 and row["usage"]["provider"] == "openai"
    # thinking and text became live captions for the Arena
    notes = [b for b in build_timeline(tk, res["run_id"])["beats"] if b["type"] == "note"]
    assert [n["src"] for n in notes] == ["thinking", "text", "text"]


def test_openrouter_cost_nudge_and_limits(tk):
    fc = FakeChat([_resp("Thinking about it.", None, finish="stop", cost=0.004),
                   _resp("Still no answer.", None, finish="stop", cost=0.004)])
    res = compat_runner.run(tk, "induction-hunt", "qwen/qwen3-test", "openrouter", client=fc, verbose=False)
    assert res["stop"] == "end_turn" and res["auto_submitted"] and res["estimated_cost_usd"] == pytest.approx(0.008)
    assert fc.calls[1]["messages"][-1] == {"role": "user", "content": compat_runner.NUDGE}
    assert fc.calls[0]["extra_body"] == {"usage": {"include": True}}
    fc = FakeChat([_resp(None, None, finish="content_filter")])
    assert compat_runner.run(tk, "induction-hunt", "gemini-test", "google", client=fc,
                             verbose=False)["stop"] == "refusal"
    fc = FakeChat([lambda kw, i=i: _resp(None, [_call(i, "budget_status", {
        "session_id": _brief(kw)["sessions"][0]["session_id"]})]) for i in range(5)])
    res = compat_runner.run(tk, "induction-hunt", "llama-test", "ollama", client=fc, max_turns=3, verbose=False)
    assert res["stop"] == "max_turns" and res["turns"] == 3 and res["estimated_cost_usd"] == 0.0


def test_provider_inference_and_schema_cleaning():
    assert compat_runner.infer_provider("claude-fable-5-2") == "anthropic"
    assert compat_runner.infer_provider("gpt-5") == "openai"
    assert compat_runner.infer_provider("o4-mini") == "openai"
    assert compat_runner.infer_provider("gemini-3-pro") == "google"
    assert compat_runner.infer_provider("meta-llama/llama-4-maverick") == "openrouter"
    assert compat_runner.infer_provider("qwen3:8b") is None
    schema = {"$schema": "x", "title": "T", "type": "object", "additionalProperties": False,
              "properties": {"seed": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": None,
                                      "title": "Seed"}}}
    g = compat_runner._clean_schema(schema, "google")
    assert g == {"type": "object", "properties": {"seed": {"type": "integer"}}}
    o = compat_runner._clean_schema(schema, "openai")
    assert "additionalProperties" in o and "anyOf" in o["properties"]["seed"] and "title" not in o


def test_cli_rejects_unknown_provider_and_bad_price(monkeypatch):
    from wsp_toolkit.agents.api_runner import main
    with pytest.raises(SystemExit, match="can't tell which provider"):
        main(["run", "induction-hunt", "--model", "mystery-model"])
    with pytest.raises(SystemExit, match="--price takes two numbers"):
        main(["run", "induction-hunt", "--model", "gpt-5", "--price", "cheap"])
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    pytest.importorskip("openai")
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        main(["run", "induction-hunt", "--model", "gpt-5"])

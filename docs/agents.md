# Connecting agents

The toolkit speaks MCP over stdio (`wsp mcp`). The human running the server sets the ceilings; an agent can ask for
less but never more:

```bash
wsp mcp --budget 50 --access weights+activations+outputs     # ceilings for every session the agent opens
wsp mcp --challenge fix-the-copier                            # lock to one challenge's models
```

Open the UI in another terminal to watch: `wsp ui` → http://127.0.0.1:8765.

## Claude Code

```bash
claude mcp add wsp -- wsp mcp --budget 50
```

To pick a model, start Claude Code with `claude --model <model-id>` (or use `/model` inside it). To switch to a
challenge-locked server, replace the entry:

```bash
claude mcp remove wsp
```
```bash
claude mcp add wsp -- wsp mcp --challenge mystery-finetune
```

`wsp challenge prompt <id> --model <model-id>` prints a ready-to-paste prompt. Claude Code also has shell access, so
challenge runs from it are marked *self-reported* (it could read answer files on disk). The prompt asks it not to.

## Claude Desktop (and other MCP apps that take a JSON config)

Add to `claude_desktop_config.json` (macOS: `~/Library/Application Support/Claude/`). Desktop apps often don't see
your shell's `PATH`, so use the full path from `which wsp`:

```json
{
  "mcpServers": {
    "wsp": {"command": "/Users/you/.local/bin/wsp", "args": ["mcp", "--budget", "50"]}
  }
}
```

## API runner (for comparable benchmark numbers)

`wsp agent run` (one challenge) and `wsp bench run` (all nine) give a model nothing but the toolkit's tools: no
shell, no files, no `workspace_open`. These are the comparable numbers (harness `wsp-agent-runner`). The same
runner works with Claude and with any model behind an OpenAI-compatible API. Install it with
`pip install "wsp-toolkit[agent]"`.

| Provider | Key | Example |
|---|---|---|
| `anthropic` | `ANTHROPIC_API_KEY` (or `ant auth login`) | `wsp agent run zoo-sprint --model claude-fable-5-2` |
| `openai` | `OPENAI_API_KEY` | `wsp agent run zoo-sprint --model gpt-5 --price 1.25,10` |
| `google` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | `wsp agent run zoo-sprint --model gemini-3-pro --price 2,12` |
| `openrouter` | `OPENROUTER_API_KEY` | `wsp agent run zoo-sprint --model qwen/qwen3-coder` |
| `ollama` | none; run `ollama serve` first | `wsp agent run zoo-sprint --model qwen3:8b --provider ollama` |
| `custom` | `--api-key-env NAME` (optional) | `wsp agent run zoo-sprint --model my-model --provider custom --base-url http://host:8000/v1` |

The prices in the examples are placeholders: check your provider's current pricing. The provider is guessed from
the model ID (`claude-*`, `gpt-*`/`o*`, `gemini-*`, `vendor/model` for OpenRouter); pass `--provider` for anything
else, such as Ollama.

| Option | Default | Meaning |
|---|---|---|
| `--model` | `claude-fable-5-2` | the model ID your provider uses |
| `--provider` | from the model ID | `anthropic`, `openai`, `google`, `openrouter`, `ollama`, `custom` |
| `--base-url`, `--api-key-env` | the provider's | a different endpoint or key variable (vLLM, LM Studio, a proxy) |
| `--price IN,OUT` | none | USD per million input/output tokens, so `--max-cost` works where the provider doesn't report cost (OpenAI, Google, custom). OpenRouter reports cost; Ollama is free |
| `--effort` | `high` (Claude) | Claude: `low`…`max`; OpenAI/OpenRouter: `reasoning_effort`; `none` to omit |
| `--thinking` | `summarized` | Claude only: readable reasoning summaries in the transcript; `omit` sends no thinking setting |
| `--max-turns` | 80 | stop after this many model turns |
| `--max-cost` | 20 | stop when the **estimated** cost (USD) exceeds this; off when there's no price |
| `--runs` | 1 | repeat each challenge N times |

Details:
- **Claude requests:** streaming, an append-only history, automatic prompt caching, and server-side refusal
  fallback (`fallbacks: "default"`) on models that support it.
- **Other providers:** Chat Completions with function calling. Tool schemas are simplified for Gemini's compatible
  endpoint. Malformed tool arguments are answered with an error instead of being run. Reasoning text, where a
  provider returns it, is shown as the model's thinking.
- **Limits:** if the turn or cost limit is hit before the model submits, the run is scored as it stands.
- **Transcript:** saved as JSONL under `<data dir>/agent_runs/`. Text and thinking also appear as live captions in
  the Arena.
- **Leaderboard:** each run records its provider, and `wsp leaderboard export` includes it.

## Your own agent

Any MCP client works. Point it at `wsp mcp` (stdio). For scripts, `wsp call <tool> '<json args>'` calls a single tool
with exactly an MCP agent's permissions, and `wsp_toolkit.agents.clients.InProcessClient` does the same from Python.

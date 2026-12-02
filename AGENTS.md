# AGENTS.md

Guidance for AI coding agents (Claude Code, Codex, Cursor, …) working in this repository, and for agents asked to
*use* WSP Bench.

## If you were asked to run WSP Bench or a challenge

```bash
pip install "wsp-toolkit[agent]"
wsp challenge prepare                       # once; builds the small models (~1–2 min, CPU)
wsp challenge list                          # the nine challenges
```

- **As an MCP agent** (you are the model being tested): the human runs
  `claude mcp add wsp -- wsp mcp --challenge <id>`. You then call `challenge_start` with your own model name as
  `agent_model`, work with the tools, and call `challenge_submit` once. Use `narrate` to tell watching humans what
  you're doing. `wsp challenge prompt <id> --model <model-id>` prints the full instructions.
- **Benchmarking a model through its API:** `wsp bench run --model <model-id>`. The provider is guessed from the
  ID, and `--provider ollama` covers local models. See `docs/agents.md` for keys and options.
- **Fair play:** use only the WSP tools. Do not read instance or truth files under the data directory, and do not
  regenerate instances from the source code. Results are self-reported unless they come from the API runner.

## If you are changing this repository

- **Setup:** Python 3.11+. On Linux without a GPU, run `pip install torch --index-url https://download.pytorch.org/whl/cpu` first.
  Then `pip install -e ".[dev,hf,pdf,agent]"`.
- **Checks before every commit:** `ruff check wsp_toolkit tests` and `pytest` (about 100 tests, about 4 minutes,
  CPU only, no network). Set `WSP_DATA_DIR` to a scratch directory for manual experiments.
- **Where things are:** see the table in `CONTRIBUTING.md`. Tools are methods on `Toolkit` (`wsp_toolkit/core/service.py`)
  registered with `@tool`, or groups in `core/extras.py`. MCP schemas come from their signatures.
- **Don't break comparability:** changes to how a challenge is generated or scored need a new `BENCH_VERSION`
  (`wsp_toolkit/challenge_defs.py`) and an issue first. Never change the leaderboard verification to accept
  something it rejected before without a test showing why.
- **Safety model:** access levels, forward-pass budgets, held-out data and human approval for exports are
  enforced in code. Keep every new tool inside them, and add a test that a lower access level is refused.
- **Docs:** user-visible changes go under `## Unreleased` in `CHANGELOG.md`. For a new tool, run
  `python scripts/gen_tool_docs.py`; its output is deterministic. Write plainly, without hype.
- **Why things are the way they are:** `DECISIONS.md`.

"""Static website: landing page, challenges, public leaderboard, how to submit.

    wsp leaderboard site --out _site                  # re-scores every submission, then renders
    wsp leaderboard site --out _site --no-verify      # quick preview

Deployed to GitHub Pages by .github/workflows/site.yml. Every build re-verifies every submission from scratch, so
the "verified" badge always reflects this build of the toolkit.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .. import __version__
from ..challenge_defs import BENCH_VERSION, CHALLENGES, SCRIPTED_BASELINE

HERE = Path(__file__).resolve().parent
REPO = "encore488/weight-space-manipulator"
REPO_URL = f"https://github.com/{REPO}"
ISSUE_URL = f"{REPO_URL}/issues/new?template=leaderboard-submission.yml"
PAPER_URL = "https://rikiyat.github.io/blog/weight-space-programming/"


def build(tk, submissions: Path, out: Path, verify: bool = True, log=print, replays: Path | None = None) -> dict:
    from ..core import leaderboard as LB

    subs = LB.load_dir(submissions) if submissions.exists() else []
    rejected = []
    accepted = []
    for s in subs:
        errs = LB.validate_schema(s)
        if errs:
            rejected.append({"file": s["_file"], "reason": "; ".join(errs)})
            continue
        if verify:
            log(f"verifying {s['_file']} ({s['agent_model']}, {len(s['runs'])} runs)")
            res = LB.verify(tk, s, log=log)
            if not res["ok"]:
                bad = [r for r in res["runs"] if not r["ok"]]
                rejected.append({"file": s["_file"], "reason": f"{len(bad)} run(s) did not re-score: " + ", ".join(
                    f"{r['challenge']} claimed {r['claimed']} got {r['rescored']}" for r in bad[:4])})
                continue
            for r, v in zip(s["runs"], res["runs"]):
                r["rescored"] = v["rescored"]
            s["_verified"] = True
        accepted.append(s)
    board = LB.aggregate(accepted)
    board["by_challenge"] = {c: sorted([e for e in board["entries"] if c in e["per_challenge"]],
                                       key=lambda e, c=c: -e["per_challenge"][c]) for c in CHALLENGES}
    board["generated"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    board["verified_by_build"] = verify
    board["rejected"] = rejected

    out.mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(exist_ok=True)
    (out / "data" / "leaderboard.json").write_text(json.dumps(board, indent=1))
    css = (HERE.parent / "ui" / "static" / "style.css").read_text() + "\n" + (HERE / "templates" / "site.css").read_text()
    (out / "style.css").write_text(css)
    shot = HERE.parent.parent / "docs" / "img" / "challenges.png"  # present in a repo checkout (CI)
    if shot.exists():
        shutil.copy(shot, out / "challenges.png")
    env = Environment(loader=FileSystemLoader(HERE / "templates"), autoescape=select_autoescape(["html"]))
    ctx = {"challenges": [{"id": k, **c} for k, c in CHALLENGES.items()], "board": board, "version": __version__,
           "bench": BENCH_VERSION, "repo_url": REPO_URL, "issue_url": ISSUE_URL, "paper_url": PAPER_URL,
           "baseline": SCRIPTED_BASELINE, "short": {k: k.replace("-", " ") for k in CHALLENGES}}
    # arena: animated replays rendered in the browser from timeline files (leaderboard/replays/*.json)
    from ..core.arena import FONTS, STATIC, font_css
    reps = []
    for f in sorted(replays.glob("*.json")) if replays and replays.exists() else []:
        try:
            reps.append(json.loads(f.read_text()))
        except ValueError as e:
            log(f"skipping replay {f.name}: {e}")
    shutil.copy(STATIC / "arena.js", out / "arena.js")
    (out / "fonts").mkdir(exist_ok=True)
    for _fam, _w, fn in FONTS:
        shutil.copy(STATIC / "fonts" / fn, out / "fonts" / fn)
    ctx["replays"] = reps
    ctx["font_css"] = font_css(base="fonts/")
    ctx["tier"] = lambda v: "t-none" if v is None else "t-hi" if v >= 0.9 else "t-good" if v >= 0.6 else \
        "t-mid" if v >= 0.3 else "t-low"
    for page in ("index.html", "leaderboard.html", "arena.html", "submit.html"):
        (out / page).write_text(env.get_template(page).render(**ctx, page=page))
    write_llms_txt(out, board)
    (out / ".nojekyll").write_text("")
    log(f"site written to {out} ({len(accepted)} entries, {len(rejected)} rejected)")
    return board


SITE_URL = "https://encore488.github.io/weight-space-manipulator/"
DOCS = HERE.parent.parent / "docs"  # present in a repo checkout (CI)
FULL_DOCS = ["README.md", "docs/challenges.md", "docs/agents.md", "docs/leaderboard.md", "docs/arena.md",
             "docs/tools/README.md"]


def write_llms_txt(out: Path, board: dict) -> None:
    """`llms.txt` (a short, link-rich summary for AI assistants and agents) and `llms-full.txt` (the main docs in
    one file), following the llmstxt.org convention."""
    top = board["entries"][0] if board.get("entries") else None
    lines = [
        "# WSP Bench",
        "",
        "> An open benchmark and toolkit for weight-space programming: AI agents reading, debugging and editing "
        "neural-network weights directly, with no gradient descent. Nine auto-scored challenges with seeded "
        "instances, an MCP server for Claude Code and other agents, an API runner for Claude, OpenAI, Gemini, "
        "OpenRouter and local Ollama models, a public leaderboard that re-scores every submission, and animated "
        "replays (the Arena). Runs on a laptop CPU. Apache-2.0.",
        "",
        "Install: `pip install \"wsp-toolkit[agent]\"` (Python 3.11+), then `wsp challenge prepare` once.",
        "Run the whole benchmark: `wsp bench run --model <model-id>` (provider guessed from the ID; "
        "`--provider ollama` for local models). Submit: `wsp leaderboard export --model <model-id> --by <handle>`.",
        "Use it from an agent: `claude mcp add wsp -- wsp mcp --challenge fix-the-copier`, then "
        "`wsp challenge prompt fix-the-copier --model <model-id>` prints the prompt.",
    ]
    if top:
        who = top["agent_model"] + (", a deterministic no-AI reference" if top["agent_model"] == SCRIPTED_BASELINE else "")
        lines += ["", f"Current top WSP-Bench score: {top['bench_score']:.3f} ({who})."]
    lines += [
        "",
        "## Docs",
        "",
        f"- [Challenges]({REPO_URL}/blob/main/docs/challenges.md): the nine tasks, scoring and fair play",
        f"- [Agents and providers]({REPO_URL}/blob/main/docs/agents.md): Claude Code, MCP clients, the API runner",
        f"- [Leaderboard]({REPO_URL}/blob/main/docs/leaderboard.md): submitting results and how they are verified",
        f"- [Arena]({REPO_URL}/blob/main/docs/arena.md): live view, replays, video export",
        f"- [Tool reference]({REPO_URL}/blob/main/docs/tools/README.md): every MCP tool with a real example",
        "",
        "## Site",
        "",
        f"- [Leaderboard]({SITE_URL}leaderboard.html)",
        f"- [Leaderboard data (JSON)]({SITE_URL}data/leaderboard.json)",
        f"- [Arena replays]({SITE_URL}arena.html)",
        f"- [How to submit]({SITE_URL}submit.html)",
        "",
        "## Optional",
        "",
        f"- [All docs in one file]({SITE_URL}llms-full.txt)",
        f"- [Source code]({REPO_URL}), [contributing]({REPO_URL}/blob/main/CONTRIBUTING.md), "
        f"[roadmap]({REPO_URL}/blob/main/ROADMAP.md), [design decisions]({REPO_URL}/blob/main/DECISIONS.md)",
        f"- [Paper that inspired it: Sparks of Weight-Space Programming]({PAPER_URL})",
    ]
    (out / "llms.txt").write_text("\n".join(lines) + "\n")
    parts = ["\n".join(lines)]
    for rel in FULL_DOCS:
        f = DOCS.parent / rel
        if f.exists():
            parts.append(f"\n\n---\n\n<!-- {rel} -->\n\n" + f.read_text())
    (out / "llms-full.txt").write_text("".join(parts) + "\n")

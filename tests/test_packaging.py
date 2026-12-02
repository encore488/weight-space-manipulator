"""Release metadata stays consistent: MCP Registry server.json, the README's mcp-name line, the package version,
and the agent-facing llms.txt on the website."""

import json
import tomllib
from pathlib import Path

import wsp_toolkit

ROOT = Path(__file__).resolve().parents[1]


def test_server_json_matches_package_and_readme():
    s = json.loads((ROOT / "server.json").read_text())
    assert s["version"] == wsp_toolkit.__version__
    assert all(p["version"] == wsp_toolkit.__version__ for p in s["packages"])
    assert len(s["description"]) <= 100
    assert f"mcp-name: {s['name']}" in (ROOT / "README.md").read_text()
    pkg = s["packages"][0]
    assert pkg["registryType"] == "pypi" and pkg["identifier"] == "wsp-toolkit"
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"]
    assert scripts["wsp-toolkit"] == scripts["wsp-mcp"]  # `uvx wsp-toolkit` starts the MCP server


def test_site_writes_llms_txt(tk, tmp_path):
    from wsp_toolkit.site.build import build
    out = tmp_path / "site"
    build(tk, tmp_path / "none", out, verify=False, log=lambda *_: None)
    txt = (out / "llms.txt").read_text()
    assert txt.startswith("# WSP Bench\n\n> ") and 'pip install "wsp-toolkit[agent]"' in txt
    assert "llms-full.txt" in txt
    full = (out / "llms-full.txt").read_text()
    assert len(full) > len(txt) and "<!-- docs/agents.md -->" in full

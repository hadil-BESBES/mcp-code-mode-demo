"""Repository hygiene and Definition-of-Done compliance tests."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_required_repository_files_exist_and_non_empty() -> None:
    """Verify required documentation, licensing, CI, and config files exist."""
    required = (
        "LICENSE",
        "README.md",
        "agent.md",
        "pyproject.toml",
        ".gitignore",
        ".env.example",
        ".pre-commit-config.yaml",
        ".github/workflows/ci.yml",
    )
    for rel_path in required:
        target = ROOT / rel_path
        assert target.is_file(), f"Missing required file: {rel_path}"
        assert target.stat().st_size > 0, f"Empty required file: {rel_path}"

    assert not (ROOT / "AGENTS.md").exists(), "Expected agent.md instead of AGENTS.md"


def test_pyproject_metadata_and_scripts() -> None:
    """Verify package metadata and all 5 CLI entry points are registered."""
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["name"] == "mcp-code-mode-demo"
    scripts = data["project"]["scripts"]
    for name in (
        "codemode-ingest",
        "codemode-plain-server",
        "codemode-server",
        "codemode-bench",
        "codemode-chart",
    ):
        assert name in scripts, f"Missing CLI script: {name}"


def test_gitignore_protects_data_and_secrets() -> None:
    """Verify .gitignore excludes local data/PDFs and secret files."""
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("data/", ".env", ".env.*", "*.pem", "*.key"):
        assert pattern in gitignore, f"Missing .gitignore rule: {pattern}"


def test_ci_workflow_references_agent_md() -> None:
    """Verify CI checks `agent.md` and not legacy `AGENTS.md`."""
    ci_text = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "agent.md" in ci_text
    assert "AGENTS.md" not in ci_text

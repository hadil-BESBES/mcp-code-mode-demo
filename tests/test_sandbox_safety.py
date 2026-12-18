"""Sandbox safety tests proving Pydantic Monty isolates hostile LLM scripts."""

from pathlib import Path

import pytest

from codemode_demo.codemode_server import MontyCodeRunner
from codemode_demo.dataset import DocumentStore, generate_synthetic_corpus
from codemode_demo.tools import DocumentTools


@pytest.fixture
def strict_runner(tmp_path: Path) -> MontyCodeRunner:
    """Create a MontyCodeRunner with tight time and memory limits."""
    db_path = tmp_path / "sandbox.db"
    generate_synthetic_corpus(db_path, num_pages=5, seed=1)
    tools = DocumentTools(DocumentStore(db_path))
    return MontyCodeRunner(
        tools,
        limits={
            "max_feed_duration_secs": 0.3,
            "max_memory": 10_000_000,
            "max_recursion_depth": 100,
            "max_suspensions": 100,
        },
    )


def test_blocks_filesystem_and_os_access(strict_runner: MontyCodeRunner) -> None:
    """Verify OS imports and host file reads fail inside the sandbox."""
    os_res = strict_runner.run("import os\nos.listdir('.')")
    assert os_res.ok is False
    assert "PermissionError" in (os_res.error or "")

    open_res = strict_runner.run("open('/etc/passwd').read()")
    assert open_res.ok is False
    assert "PermissionError" in (open_res.error or "")


def test_enforces_timeout_and_memory_limits(strict_runner: MontyCodeRunner) -> None:
    """Verify infinite loops and memory bombs terminate safely."""
    loop_res = strict_runner.run("while True:\n    pass")
    assert loop_res.ok is False
    assert "TimeoutError" in (loop_res.error or "")

    mem_res = strict_runner.run("x = [0] * 10_000_000\nlen(x)")
    assert mem_res.ok is False
    assert "MemoryError" in (mem_res.error or "")


def test_runner_recovers_after_hostile_scripts(
    strict_runner: MontyCodeRunner,
) -> None:
    """Verify subsequent valid scripts still succeed after blocked attempts."""
    _ = strict_runner.run("while True:\n    pass")
    follow_up = strict_runner.run("get_corpus_info()['page_count']")
    assert follow_up.ok is True
    assert follow_up.result == 5
    assert follow_up.tool_calls_made == 1

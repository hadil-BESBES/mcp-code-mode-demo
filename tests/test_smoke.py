"""Smoke tests for Step 1 environment and dependency verification."""

import importlib

import pydantic_monty

import codemode_demo


def test_core_dependencies_importable() -> None:
    """Verify all required runtime packages import cleanly."""
    assert codemode_demo.__version__ == "0.1.0"
    for module_name in (
        "fastmcp",
        "pydantic_monty",
        "pymupdf",
        "ollama",
        "openai",
        "pydantic",
        "rich",
    ):
        assert importlib.import_module(module_name) is not None


def test_monty_executes_with_external_callback() -> None:
    """Verify Monty executes Python code safely with host callbacks."""
    printer = pydantic_monty.CollectString()
    with pydantic_monty.Monty() as pool:
        with pool.checkout(limits={"max_feed_duration_secs": 5.0}) as session:
            result = session.feed_run(
                "val = double(x) + y\nprint(f'computed={val}')\nval",
                inputs={"x": 5, "y": 1},
                external_lookup={"double": lambda x: x * 2},
                print_callback=printer,
            )

    assert result == 11
    assert "computed=11" in printer.output

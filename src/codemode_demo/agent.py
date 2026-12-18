"""MCP agent loop and pluggable LLM backends (Ollama & OpenAI-compatible)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any, Literal, Protocol

import ollama
import openai
from fastmcp import Client, FastMCP

from codemode_demo.models import (
    AgentRunResult,
    LLMResponse,
    ToolCallRequest,
    TurnTrace,
)

PLAIN_SYSTEM_PROMPT = (
    "You are an accurate document analyst connected to an MCP server.\n"
    "Use `list_pages` to discover page_ids in the requested range, then call "
    "`get_page(page_id)` to inspect each page's body text. Do not guess from "
    "titles alone.\n"
    "In your final answer, list every matching `page_id` verbatim along with a "
    "short excerpt."
)

CODEMODE_SYSTEM_PROMPT = (
    "You are an accurate document analyst connected to a Code Mode MCP gateway.\n"
    "1. Call `run_script(code=...)` ONCE with plain Python code (no imports).\n"
    "2. Inside `code`, call `list_pages(...)` and `get_page(...)` directly — "
    "NEVER call `run_script` inside `code`.\n"
    "3. Return or print ONLY the matching `page_id`s and short excerpts around "
    "the matched term.\n"
    "4. In your final answer, list every matching `page_id` verbatim with a "
    "short excerpt."
)


class LLMBackend(Protocol):
    """Protocol for async chat-completion backends supporting tool calling."""

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        """Send chat history + tool schemas and return normalized response."""


def _parse_arguments(raw_args: Any) -> dict[str, Any]:
    """Normalize tool call arguments into a dictionary."""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {"raw": raw_args}
    return {}


class OllamaBackend:
    """Async LLM backend powered by a local Ollama server."""

    def __init__(
        self,
        model: str,
        *,
        num_ctx: int = 32768,
        think: bool = False,
        temperature: float = 0.0,
        host: str | None = None,
    ) -> None:
        self.model = model
        self.num_ctx = num_ctx
        self.think = think
        self.temperature = temperature
        self._client = ollama.AsyncClient(host=host)

    @staticmethod
    def _format_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Format canonical messages for Ollama (dict tool-call arguments)."""
        formatted: list[dict[str, Any]] = []
        for msg in messages:
            entry: dict[str, Any] = {
                "role": msg["role"],
                "content": msg.get("content", "") or "",
            }
            if msg["role"] == "assistant" and msg.get("tool_calls"):
                entry["tool_calls"] = [
                    {
                        "type": "function",
                        "function": {
                            "name": tc["function"]["name"],
                            "arguments": _parse_arguments(tc["function"]["arguments"]),
                        },
                    }
                    for tc in msg["tool_calls"]
                ]
            if msg["role"] == "tool" and msg.get("name"):
                entry["tool_name"] = msg["name"]
            formatted.append(entry)
        return formatted

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        """Invoke `ollama.AsyncClient.chat` and extract response & token counts."""
        response = await self._client.chat(
            model=self.model,
            messages=self._format_messages(messages),
            tools=tools or None,
            think=self.think,
            options={"num_ctx": self.num_ctx, "temperature": self.temperature},
        )
        raw_calls = response.message.tool_calls or []
        parsed_calls = [
            ToolCallRequest(
                id=f"call_{idx}",
                name=tc.function.name,
                arguments=_parse_arguments(tc.function.arguments),
            )
            for idx, tc in enumerate(raw_calls, start=1)
        ]
        return LLMResponse(
            content=response.message.content or "",
            tool_calls=parsed_calls,
            prompt_tokens=int(response.prompt_eval_count or 0),
            completion_tokens=int(response.eval_count or 0),
        )


class OpenAICompatBackend:
    """Async LLM backend for OpenAI or any OpenAI-compatible HTTP endpoint."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self._client = openai.AsyncOpenAI(base_url=base_url, api_key=api_key)

    @staticmethod
    def _format_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Format canonical messages for OpenAI (JSON-string tool arguments)."""
        formatted: list[dict[str, Any]] = []
        for msg in messages:
            entry: dict[str, Any] = {
                "role": msg["role"],
                "content": msg.get("content", "") or "",
            }
            if msg["role"] == "assistant" and msg.get("tool_calls"):
                entry["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["function"]["name"],
                            "arguments": (
                                tc["function"]["arguments"]
                                if isinstance(tc["function"]["arguments"], str)
                                else json.dumps(tc["function"]["arguments"])
                            ),
                        },
                    }
                    for tc in msg["tool_calls"]
                ]
            if msg["role"] == "tool":
                entry["tool_call_id"] = msg["tool_call_id"]
            formatted.append(entry)
        return formatted

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        """Call OpenAI-compatible chat completions API and normalize output."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": self._format_messages(messages),
            "temperature": self.temperature,
        }
        if tools:
            kwargs["tools"] = tools

        response = await self._client.chat.completions.create(**kwargs)
        message = response.choices[0].message
        raw_calls = message.tool_calls or []
        parsed_calls = [
            ToolCallRequest(
                id=tc.id,
                name=tc.function.name,
                arguments=_parse_arguments(tc.function.arguments),
            )
            for tc in raw_calls
        ]
        usage = response.usage
        return LLMResponse(
            content=message.content or "",
            tool_calls=parsed_calls,
            prompt_tokens=int(usage.prompt_tokens or 0) if usage else 0,
            completion_tokens=int(usage.completion_tokens or 0) if usage else 0,
        )


def mcp_tools_to_llm_tools(mcp_tools: list[Any]) -> list[dict[str, Any]]:
    """Convert FastMCP Tool definitions into OpenAI/Ollama tool JSON schemas."""
    converted: list[dict[str, Any]] = []
    for tool in mcp_tools:
        schema = getattr(tool, "input_schema", None) or {
            "type": "object",
            "properties": {},
        }
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": schema,
                },
            }
        )
    return converted


def grade_matches(
    final_answer: str,
    expected_ids: list[str],
    candidate_ids: list[str],
) -> tuple[list[str], float, float]:
    """Score verbatim `page_id` mentions in `final_answer` against ground truth."""
    matched = [pid for pid in candidate_ids if pid in final_answer]
    expected_set = set(expected_ids)
    matched_set = set(matched)
    true_positives = len(expected_set & matched_set)

    if not matched_set:
        precision = 1.0 if not expected_set else 0.0
    else:
        precision = true_positives / len(matched_set)

    if not expected_set:
        recall = 1.0 if not matched_set else 0.0
    else:
        recall = true_positives / len(expected_set)

    return matched, round(precision, 4), round(recall, 4)


def _serialize_tool_result(res: Any) -> tuple[str, Any]:
    """Serialize a FastMCP CallToolResult into JSON text and parsed data."""
    data = getattr(res, "data", None)
    if data is not None:
        return json.dumps(data, ensure_ascii=False), data
    content = getattr(res, "content", None) or []
    parts = [getattr(item, "text", str(item)) for item in content]
    text = "\n".join(parts)
    try:
        return text, json.loads(text)
    except json.JSONDecodeError:
        return text, None


class MCPAgent:
    """Tool-calling agent loop connected to any FastMCP server via `Client`."""

    def __init__(
        self,
        backend: LLMBackend,
        *,
        mode: Literal["plain", "codemode"],
        model_name: str,
        max_turns: int = 45,
        on_turn: (
            Callable[[Literal["plain", "codemode"], TurnTrace, bool], None] | None
        ) = None,
    ) -> None:
        self.backend = backend
        self.mode = mode
        self.model_name = model_name
        self.max_turns = max_turns
        self.on_turn = on_turn

    async def run(
        self,
        server: FastMCP,
        prompt: str,
        *,
        page_limit: int,
        keyword: str,
        expected_page_ids: list[str],
        candidate_page_ids: list[str],
    ) -> AgentRunResult:
        """Execute the prompt against `server` and collect full token telemetry."""
        system_prompt = (
            PLAIN_SYSTEM_PROMPT if self.mode == "plain" else CODEMODE_SYSTEM_PROMPT
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        total_prompt = 0
        total_completion = 0
        peak_context = 0
        mcp_calls_count = 0
        sandbox_calls_count = 0
        scripts_run: list[str] = []
        traces: list[TurnTrace] = []
        final_answer = ""
        hit_max_turns = False
        error_msg: str | None = None

        t0 = time.perf_counter()
        try:
            async with Client(server) as client:
                llm_tools = mcp_tools_to_llm_tools(await client.list_tools())

                for turn in range(1, self.max_turns + 1):
                    reply = await self.backend.chat(messages, llm_tools)
                    total_prompt += reply.prompt_tokens
                    total_completion += reply.completion_tokens
                    peak_context = max(peak_context, reply.prompt_tokens)

                    turn_tools = [tc.name for tc in reply.tool_calls]
                    turn_sandbox_calls = 0

                    if not reply.tool_calls:
                        final_answer = reply.content
                        trace = TurnTrace(
                            turn=turn,
                            prompt_tokens=reply.prompt_tokens,
                            completion_tokens=reply.completion_tokens,
                        )
                        traces.append(trace)
                        if self.on_turn is not None:
                            self.on_turn(self.mode, trace, True)
                        break

                    messages.append(
                        {
                            "role": "assistant",
                            "content": reply.content,
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": tc.arguments,
                                    },
                                }
                                for tc in reply.tool_calls
                            ],
                        }
                    )

                    for tc in reply.tool_calls:
                        mcp_calls_count += 1
                        if tc.name == "run_script":
                            scripts_run.append(str(tc.arguments.get("code", "")))
                        try:
                            raw_res = await client.call_tool(tc.name, tc.arguments)
                            tool_text, parsed_data = _serialize_tool_result(raw_res)
                        except Exception as exc:
                            parsed_data = {"error": f"{type(exc).__name__}: {exc}"}
                            tool_text = json.dumps(parsed_data)

                        if (
                            isinstance(parsed_data, dict)
                            and "tool_calls_made" in parsed_data
                        ):
                            calls = int(parsed_data.get("tool_calls_made") or 0)
                            sandbox_calls_count += calls
                            turn_sandbox_calls += calls

                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "name": tc.name,
                                "content": tool_text,
                            }
                        )

                    trace = TurnTrace(
                        turn=turn,
                        prompt_tokens=reply.prompt_tokens,
                        completion_tokens=reply.completion_tokens,
                        mcp_tool_calls=turn_tools,
                        sandbox_tool_calls=turn_sandbox_calls,
                    )
                    traces.append(trace)
                    if self.on_turn is not None:
                        self.on_turn(self.mode, trace, False)
                else:
                    hit_max_turns = True
                    final_answer = reply.content
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"

        elapsed = time.perf_counter() - t0
        matched, precision, recall = grade_matches(
            final_answer, expected_page_ids, candidate_page_ids
        )

        return AgentRunResult(
            mode=self.mode,
            model=self.model_name,
            page_limit=page_limit,
            keyword=keyword,
            turns=len(traces),
            mcp_tool_calls=mcp_calls_count,
            sandbox_tool_calls=sandbox_calls_count,
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_completion,
            total_tokens=total_prompt + total_completion,
            peak_context_tokens=peak_context,
            elapsed_seconds=round(elapsed, 3),
            final_answer=final_answer,
            scripts_run=scripts_run,
            expected_page_ids=expected_page_ids,
            matched_page_ids=matched,
            precision=precision,
            recall=recall,
            hit_max_turns=hit_max_turns,
            error=error_msg,
            traces=traces,
        )

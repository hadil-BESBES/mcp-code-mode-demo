"""Pydantic v2 domain models for the document corpus and MCP tools."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class PageSummary(BaseModel):
    """Lightweight metadata for a single indexed document page."""

    page_id: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1)
    page_number: int = Field(..., ge=1)
    title: str = Field(..., min_length=1)
    char_count: int = Field(..., ge=0)


class PageContent(PageSummary):
    """Full page metadata including extracted body text."""

    body: str


class PageListResult(BaseModel):
    """Paginated listing of indexed pages returned by `list_pages`."""

    total: int = Field(..., ge=0)
    offset: int = Field(..., ge=0)
    limit: int = Field(..., ge=1, le=200)
    has_more: bool
    pages: list[PageSummary]


class CorpusStats(BaseModel):
    """Summary statistics for an ingested document database."""

    source_kind: Literal["pdf", "synthetic"]
    document_count: int = Field(..., ge=0)
    page_count: int = Field(..., ge=0)
    total_chars: int = Field(..., ge=0)
    est_tokens: int = Field(..., ge=0)
    db_path: str


class ToolSpec(BaseModel):
    """Schema/documentation entry returned by Code Mode's `list_tools`."""

    name: str = Field(..., min_length=1)
    signature: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    returns: str = Field(..., min_length=1)


class ScriptExecutionResult(BaseModel):
    """Structured outcome from executing Python inside the Monty sandbox."""

    ok: bool
    result: Any = None
    stdout: str = ""
    tool_calls_made: int = Field(default=0, ge=0)
    error: str | None = None


class ToolCallRequest(BaseModel):
    """Normalized tool invocation emitted by an LLM backend."""

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMResponse(BaseModel):
    """Normalized single-turn response and token usage from an LLM backend."""

    content: str = ""
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)


class TurnTrace(BaseModel):
    """Per-turn telemetry recorded during an `MCPAgent` run."""

    turn: int = Field(..., ge=1)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    mcp_tool_calls: list[str] = Field(default_factory=list)
    sandbox_tool_calls: int = Field(default=0, ge=0)


class AgentRunResult(BaseModel):
    """Complete telemetry, scripts, and accuracy scores for one benchmark run."""

    mode: Literal["plain", "codemode"]
    model: str
    page_limit: int = Field(..., ge=1)
    keyword: str
    turns: int = Field(..., ge=0)
    mcp_tool_calls: int = Field(..., ge=0)
    sandbox_tool_calls: int = Field(default=0, ge=0)
    total_prompt_tokens: int = Field(..., ge=0)
    total_completion_tokens: int = Field(..., ge=0)
    total_tokens: int = Field(..., ge=0)
    peak_context_tokens: int = Field(..., ge=0)
    elapsed_seconds: float = Field(..., ge=0.0)
    final_answer: str = ""
    scripts_run: list[str] = Field(default_factory=list)
    expected_page_ids: list[str] = Field(default_factory=list)
    matched_page_ids: list[str] = Field(default_factory=list)
    precision: float = Field(default=0.0, ge=0.0, le=1.0)
    recall: float = Field(default=0.0, ge=0.0, le=1.0)
    hit_max_turns: bool = False
    error: str | None = None
    traces: list[TurnTrace] = Field(default_factory=list)

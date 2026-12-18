"""Shared document tools used identically by Plain MCP and Code Mode MCP."""

from typing import Any

from codemode_demo.dataset import DocumentStore


class DocumentTools:
    """Read-only tool facade over a `DocumentStore` instance.

    Note: Body text search is intentionally omitted so that filtering must be
    performed either by the LLM (Plain MCP) or inside Monty (Code Mode).
    """

    def __init__(self, store: DocumentStore) -> None:
        self.store = store

    def get_corpus_info(self) -> dict[str, Any]:
        """Return summary statistics (document count, page count, est. tokens)."""
        return self.store.get_stats().model_dump()

    def list_pages(self, offset: int = 0, limit: int = 20) -> dict[str, Any]:
        """Return a paginated list of page metadata without body text."""
        return self.store.list_pages(offset=offset, limit=limit).model_dump()

    def get_page(self, page_id: str) -> dict[str, Any]:
        """Return full metadata and body text for a single `page_id`."""
        return self.store.get_page(page_id).model_dump()

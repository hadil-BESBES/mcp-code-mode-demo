"""Unit tests for the shared DocumentTools facade."""

from pathlib import Path

import pytest

from codemode_demo.dataset import DocumentStore, generate_synthetic_corpus
from codemode_demo.tools import DocumentTools


@pytest.fixture
def tools(tmp_path: Path) -> DocumentTools:
    """Create a DocumentTools instance backed by a small synthetic corpus."""
    db_path = tmp_path / "tools_test.db"
    generate_synthetic_corpus(db_path, num_pages=25, seed=123)
    return DocumentTools(DocumentStore(db_path))


def test_get_corpus_info(tools: DocumentTools) -> None:
    """Verify corpus summary returns expected page and document counts."""
    info = tools.get_corpus_info()
    assert info["source_kind"] == "synthetic"
    assert info["page_count"] == 25
    assert info["document_count"] == 3
    assert info["est_tokens"] > 0


def test_list_pages_pagination_and_no_body(tools: DocumentTools) -> None:
    """Verify `list_pages` paginates cleanly and never leaks body text."""
    page1 = tools.list_pages(offset=0, limit=10)
    assert page1["total"] == 25
    assert page1["has_more"] is True
    assert len(page1["pages"]) == 10
    assert "body" not in page1["pages"][0]

    page3 = tools.list_pages(offset=20, limit=10)
    assert page3["has_more"] is False
    assert len(page3["pages"]) == 5


def test_get_page_and_missing_key(tools: DocumentTools) -> None:
    """Verify `get_page` returns full text and raises KeyError when missing."""
    first_id = tools.list_pages(offset=0, limit=1)["pages"][0]["page_id"]
    page = tools.get_page(first_id)
    assert page["page_id"] == first_id
    assert len(page["body"]) > 100

    with pytest.raises(KeyError):
        tools.get_page("nonexistent.md#p999")

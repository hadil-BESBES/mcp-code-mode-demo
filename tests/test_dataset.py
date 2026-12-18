"""Unit tests for Pydantic models, SQLite DocumentStore, PDF & synthetic ingestion."""

import json
from pathlib import Path

import pymupdf
import pytest
from pydantic import ValidationError

from codemode_demo.dataset import (
    DocumentStore,
    generate_synthetic_corpus,
    ingest_pdf_dir,
)
from codemode_demo.models import PageListResult, PageSummary


def _create_sample_pdf(path: Path, pages_text: list[str]) -> None:
    """Create a multi-page PDF at `path` for unit testing."""
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()


def test_model_validation_errors() -> None:
    """Verify Pydantic models enforce field constraints."""
    with pytest.raises(ValidationError):
        PageSummary(
            page_id="",
            source="doc.pdf",
            page_number=1,
            title="Valid Title",
            char_count=10,
        )

    with pytest.raises(ValidationError):
        PageSummary(
            page_id="doc.pdf#p001",
            source="doc.pdf",
            page_number=0,
            title="Valid Title",
            char_count=10,
        )

    with pytest.raises(ValidationError):
        PageListResult(
            total=10,
            offset=0,
            limit=201,
            has_more=False,
            pages=[],
        )


def test_synthetic_corpus_determinism_and_ground_truth(tmp_path: Path) -> None:
    """Verify synthetic generator is deterministic and matches ground truth."""
    db_a = tmp_path / "synth_a.db"
    db_b = tmp_path / "synth_b.db"

    stats_a = generate_synthetic_corpus(db_a, num_pages=30, seed=7)
    stats_b = generate_synthetic_corpus(db_b, num_pages=30, seed=7)

    assert stats_a.source_kind == "synthetic"
    assert stats_a.page_count == 30
    assert stats_a.total_chars == stats_b.total_chars

    store_a = DocumentStore(db_a)
    store_b = DocumentStore(db_b)
    listing_a = store_a.list_pages(offset=0, limit=30)
    listing_b = store_b.list_pages(offset=0, limit=30)
    assert [p.page_id for p in listing_a.pages] == [p.page_id for p in listing_b.pages]

    for summary in listing_a.pages:
        assert "mcp" not in summary.title.lower()
        assert "model context protocol" not in summary.title.lower()

    expected_hits = json.loads(store_a.get_metadata("synthetic_ground_truth") or "[]")
    actual_hits = [
        p.page_id for p in store_a.find_keyword_hits(["Model Context Protocol"])
    ]
    assert actual_hits == expected_hits
    assert len(actual_hits) == 3


def test_ingest_pdf_dir_interleaving_and_min_chars(tmp_path: Path) -> None:
    """Verify PDF ingestion extracts text, drops near-empty pages, and interleaves."""
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    long_filler = "Artificial intelligence systems require careful evaluation. " * 3

    _create_sample_pdf(
        pdf_dir / "alpha.pdf",
        [
            f"Alpha page 1 content. {long_filler}",
            "tiny",  # below min_chars -> skipped
            f"Alpha page 3 content mentions sovereign AI. {long_filler}",
        ],
    )
    _create_sample_pdf(
        pdf_dir / "beta.pdf",
        [
            f"Beta page 1 content. {long_filler}",
            f"Beta page 2 content. {long_filler}",
        ],
    )

    db_path = tmp_path / "docs.db"
    stats = ingest_pdf_dir(pdf_dir, db_path=db_path, min_chars=80, interleave=True)

    assert stats.source_kind == "pdf"
    assert stats.document_count == 2
    assert stats.page_count == 4

    store = DocumentStore(db_path)
    ordered_ids = [p.page_id for p in store.list_pages(offset=0, limit=10).pages]
    assert ordered_ids == [
        "alpha.pdf#p001",
        "beta.pdf#p001",
        "alpha.pdf#p003",
        "beta.pdf#p002",
    ]

    hits = store.find_keyword_hits(["sovereign AI"])
    assert [h.page_id for h in hits] == ["alpha.pdf#p003"]


def test_ingest_pdf_dir_errors(tmp_path: Path) -> None:
    """Verify missing or empty PDF directories raise clear exceptions."""
    with pytest.raises(FileNotFoundError):
        ingest_pdf_dir(tmp_path / "missing", db_path=tmp_path / "out.db")

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError):
        ingest_pdf_dir(empty_dir, db_path=tmp_path / "out.db")

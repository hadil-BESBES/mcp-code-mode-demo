"""SQLite document store, PDF page ingester, and synthetic corpus generator."""

from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
from itertools import zip_longest
from pathlib import Path
from typing import Literal

import pymupdf
from rich.console import Console
from rich.table import Table

from codemode_demo.models import CorpusStats, PageContent, PageListResult, PageSummary

DEFAULT_PDF_DB = Path("data/docs.db")
DEFAULT_SYNTHETIC_DB = Path("data/synthetic.db")

_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

_SYNTH_TOPICS = [
    "Cloud Infrastructure",
    "Billing Pipeline",
    "Observability Stack",
    "Search Indexing",
    "Access Governance",
    "Edge Caching",
    "Queue Partitioning",
    "Telemetry Ingestion",
    "Release Automation",
    "Database Sharding",
]

_SYNTH_PARAGRAPHS = [
    (
        "During Q3 planning, platform teams focused on reducing tail latency across "
        "regional API gateways. Load tests confirmed that connection pooling and "
        "adaptive timeouts cut p99 response times by 28 percent without increasing "
        "compute reservations across primary availability zones."
    ),
    (
        "Operational runbooks were updated to standardize incident triage and "
        "postmortem templates. Each service owner now maintains explicit SLO error "
        "budgets, automated canary rollbacks, and structured audit logs exported to "
        "cold storage for 90-day compliance retention."
    ),
    (
        "Storage compaction jobs were moved to off-peak maintenance windows after "
        "profiling revealed CPU contention with daytime analytics queries. Isolating "
        "background I/O queues stabilized read throughput and prevented cascading "
        "retries in downstream batch consumers."
    ),
    (
        "Cross-functional reviews highlighted the need for deterministic schema "
        "migrations and backward-compatible contract tests. Feature flags now decouple "
        "binary deployments from customer-facing rollouts across all tier-one services."
    ),
    (
        "Cost attribution dashboards now tag compute, egress, and cache utilization "
        "by team namespace on an hourly basis. Weekly budget alerts give engineering "
        "leads early visibility into unexpected traffic spikes or misconfigured "
        "autoscalers."
    ),
]

_SYNTH_HIT_PARAGRAPH = (
    "As part of our internal tooling modernization, the engineering productivity group "
    "piloted a Model Context Protocol (MCP) gateway so an AI agent can query internal "
    "runbooks safely without flooding its prompt context with raw documentation dumps."
)


def _normalize_text(raw_text: str) -> str:
    """Normalize PDF-extracted whitespace while preserving paragraph breaks."""
    lines = [_SPACE_RE.sub(" ", line).strip() for line in raw_text.splitlines()]
    joined = "\n".join(lines)
    return _MULTI_NEWLINE_RE.sub("\n\n", joined).strip()


class DocumentStore:
    """SQLite-backed store for paginated document pages and corpus metadata."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_schema(self) -> None:
        """Create tables and indexes if they do not already exist."""
        with self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS pages (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    page_id TEXT UNIQUE NOT NULL,
                    source TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    char_count INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_pages_source ON pages(source);
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """)

    def replace_pages(
        self,
        pages: list[PageContent],
        source_kind: Literal["pdf", "synthetic"],
        metadata: dict[str, str] | None = None,
    ) -> CorpusStats:
        """Replace all indexed pages and metadata inside a single transaction."""
        self.init_schema()
        meta_items = {"source_kind": source_kind}
        if metadata:
            meta_items.update(metadata)

        with self._connect() as conn:
            conn.execute("DELETE FROM pages")
            conn.execute("DELETE FROM sqlite_sequence WHERE name = 'pages'")
            conn.execute("DELETE FROM metadata")
            conn.executemany(
                """
                INSERT INTO pages
                    (page_id, source, page_number, title, body, char_count)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        page.page_id,
                        page.source,
                        page.page_number,
                        page.title,
                        page.body,
                        page.char_count,
                    )
                    for page in pages
                ],
            )
            conn.executemany(
                "INSERT INTO metadata (key, value) VALUES (?, ?)",
                list(meta_items.items()),
            )
        return self.get_stats()

    def list_pages(self, offset: int = 0, limit: int = 20) -> PageListResult:
        """Return a paginated slice of page summaries ordered by ingestion sequence."""
        if offset < 0:
            raise ValueError("offset must be >= 0")
        if not 1 <= limit <= 200:
            raise ValueError("limit must be between 1 and 200")

        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
            rows = conn.execute(
                """
                SELECT page_id, source, page_number, title, char_count
                FROM pages
                ORDER BY seq ASC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()

        summaries = [PageSummary(**dict(row)) for row in rows]
        return PageListResult(
            total=total,
            offset=offset,
            limit=limit,
            has_more=(offset + len(summaries)) < total,
            pages=summaries,
        )

    def get_page(self, page_id: str) -> PageContent:
        """Fetch full content for a single page by `page_id`."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT page_id, source, page_number, title, body, char_count
                FROM pages
                WHERE page_id = ?
                """,
                (page_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Page not found: {page_id}")
        return PageContent(**dict(row))

    def get_metadata(self, key: str) -> str | None:
        """Read a single metadata value by key, if present."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM metadata WHERE key = ?", (key,)
            ).fetchone()
        return str(row["value"]) if row is not None else None

    def get_stats(self) -> CorpusStats:
        """Compute corpus-level document, page, and estimated token statistics."""
        with self._connect() as conn:
            row = conn.execute("""
                SELECT
                    COUNT(DISTINCT source) AS document_count,
                    COUNT(*) AS page_count,
                    COALESCE(SUM(char_count), 0) AS total_chars
                FROM pages
                """).fetchone()
            kind_row = conn.execute(
                "SELECT value FROM metadata WHERE key = 'source_kind'"
            ).fetchone()

        source_kind: Literal["pdf", "synthetic"] = (
            "pdf" if kind_row and kind_row["value"] == "pdf" else "synthetic"
        )
        total_chars = int(row["total_chars"])
        return CorpusStats(
            source_kind=source_kind,
            document_count=int(row["document_count"]),
            page_count=int(row["page_count"]),
            total_chars=total_chars,
            est_tokens=total_chars // 4,
            db_path=str(self.db_path),
        )

    def find_keyword_hits(
        self, keywords: list[str], max_pages: int | None = None
    ) -> list[PageSummary]:
        """Benchmark/inspection helper: find pages whose body mentions any keyword."""
        lowered = [kw.lower() for kw in keywords if kw]
        if not lowered:
            return []

        query = (
            "SELECT page_id, source, page_number, title, body, char_count "
            "FROM pages ORDER BY seq ASC"
        )
        params: tuple[int, ...] = ()
        if max_pages is not None:
            query += " LIMIT ?"
            params = (max_pages,)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        hits: list[PageSummary] = []
        for row in rows:
            body_lower = str(row["body"]).lower()
            if any(kw in body_lower for kw in lowered):
                hits.append(
                    PageSummary(
                        page_id=row["page_id"],
                        source=row["source"],
                        page_number=row["page_number"],
                        title=row["title"],
                        char_count=row["char_count"],
                    )
                )
        return hits


def ingest_pdf_dir(
    pdf_dir: Path | str,
    db_path: Path | str = DEFAULT_PDF_DB,
    min_chars: int = 80,
    interleave: bool = True,
) -> CorpusStats:
    """Extract text page-by-page from all PDFs in `pdf_dir` into SQLite."""
    source_dir = Path(pdf_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"PDF directory not found: {source_dir}")

    pdf_files = sorted(source_dir.glob("*.pdf"))
    if not pdf_files:
        raise ValueError(f"No PDF files found in: {source_dir}")

    per_pdf_pages: list[list[PageContent]] = []
    for pdf_path in pdf_files:
        doc_pages: list[PageContent] = []
        with pymupdf.open(pdf_path) as doc:
            for page_index, page in enumerate(doc, start=1):
                body = _normalize_text(page.get_text("text"))
                if len(body) < min_chars:
                    continue
                doc_pages.append(
                    PageContent(
                        page_id=f"{pdf_path.name}#p{page_index:03d}",
                        source=pdf_path.name,
                        page_number=page_index,
                        title=f"{pdf_path.stem} (p.{page_index})",
                        body=body,
                        char_count=len(body),
                    )
                )
        if doc_pages:
            per_pdf_pages.append(doc_pages)

    if interleave:
        ordered_pages = [
            page
            for group in zip_longest(*per_pdf_pages)
            for page in group
            if page is not None
        ]
    else:
        ordered_pages = [page for group in per_pdf_pages for page in group]

    store = DocumentStore(db_path)
    return store.replace_pages(
        ordered_pages,
        source_kind="pdf",
        metadata={"pdf_dir": str(source_dir), "interleaved": str(interleave).lower()},
    )


def generate_synthetic_corpus(
    db_path: Path | str = DEFAULT_SYNTHETIC_DB,
    num_pages: int = 300,
    seed: int = 42,
) -> CorpusStats:
    """Generate a deterministic corpus of realistic multi-paragraph one-pagers."""
    if num_pages < 1:
        raise ValueError("num_pages must be >= 1")

    rng = random.Random(seed)
    pages: list[PageContent] = []
    ground_truth_ids: list[str] = []

    for idx in range(num_pages):
        doc_num = (idx // 10) + 1
        page_num = (idx % 10) + 1
        topic = _SYNTH_TOPICS[idx % len(_SYNTH_TOPICS)]
        source_name = f"internal-memo-{doc_num:02d}.md"
        page_id = f"{source_name}#p{page_num:03d}"
        title = f"{topic} Operations Review — Doc {doc_num:02d} (p.{page_num})"

        chosen = rng.sample(_SYNTH_PARAGRAPHS, k=4)
        is_hit = idx % 10 == 4
        if is_hit:
            insert_at = rng.randint(1, len(chosen) - 1)
            chosen.insert(insert_at, _SYNTH_HIT_PARAGRAPH)
            ground_truth_ids.append(page_id)

        body = (
            f"Section: {topic} | Quarter: Q{(idx % 4) + 1} | Revision {idx + 1}\n\n"
            + "\n\n".join(chosen)
        )
        pages.append(
            PageContent(
                page_id=page_id,
                source=source_name,
                page_number=page_num,
                title=title,
                body=body,
                char_count=len(body),
            )
        )

    store = DocumentStore(db_path)
    return store.replace_pages(
        pages,
        source_kind="synthetic",
        metadata={
            "seed": str(seed),
            "synthetic_ground_truth": json.dumps(ground_truth_ids),
        },
    )


def _print_ingestion_report(store: DocumentStore, stats: CorpusStats) -> None:
    """Print corpus stats and candidate keyword hit counts across slice sizes."""
    console = Console()

    summary = Table(title="Corpus Ingestion Summary")
    summary.add_column("Metric", style="bold cyan")
    summary.add_column("Value", justify="right")
    summary.add_row("Source kind", stats.source_kind)
    summary.add_row("Documents", str(stats.document_count))
    summary.add_row("Indexed pages", str(stats.page_count))
    summary.add_row("Total characters", f"{stats.total_chars:,}")
    summary.add_row("Estimated tokens (~4 chars/tok)", f"{stats.est_tokens:,}")
    summary.add_row("SQLite DB", stats.db_path)
    console.print(summary)

    candidate_queries: list[tuple[str, list[str]]] = [
        ("MCP / Model Context Protocol", ["MCP", "Model Context Protocol"]),
        ("sovereign", ["sovereign"]),
        ("EU AI Act / RIA", ["EU AI Act", "RIA"]),
        ("inference", ["inference"]),
        ("ROI", ["ROI"]),
        ("agent", ["agent"]),
    ]

    hits_table = Table(title="Candidate Keyword Hits by Page Slice")
    hits_table.add_column("Query Keywords", style="bold")
    hits_table.add_column("First 30", justify="right")
    hits_table.add_column("First 100", justify="right")
    hits_table.add_column(f"All ({stats.page_count})", justify="right")

    for label, keywords in candidate_queries:
        c30 = len(store.find_keyword_hits(keywords, max_pages=30))
        c100 = len(store.find_keyword_hits(keywords, max_pages=100))
        call = len(store.find_keyword_hits(keywords, max_pages=None))
        hits_table.add_row(label, str(c30), str(c100), str(call))

    console.print(hits_table)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for ingesting PDFs or generating a synthetic corpus."""
    parser = argparse.ArgumentParser(
        description="Ingest local PDFs or generate a synthetic corpus into SQLite."
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=None,
        help="Directory of PDF files to ingest page-by-page.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate a deterministic synthetic corpus instead of reading PDFs.",
    )
    parser.add_argument(
        "--num-pages",
        type=int,
        default=300,
        help="Number of synthetic pages to generate (default: 300).",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Output SQLite DB path (defaults to data/docs.db or data/synthetic.db).",
    )
    parser.add_argument(
        "--no-interleave",
        action="store_true",
        help="Keep PDF pages grouped by file instead of round-robin interleaving.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for synthetic generation (default: 42).",
    )

    args = parser.parse_args(argv)
    if args.pdf_dir is not None and args.synthetic:
        parser.error("Choose either --pdf-dir or --synthetic, not both.")

    if args.pdf_dir is not None:
        db_path = args.db or DEFAULT_PDF_DB
        stats = ingest_pdf_dir(
            args.pdf_dir, db_path=db_path, interleave=not args.no_interleave
        )
    else:
        db_path = args.db or DEFAULT_SYNTHETIC_DB
        stats = generate_synthetic_corpus(
            db_path=db_path, num_pages=args.num_pages, seed=args.seed
        )

    _print_ingestion_report(DocumentStore(db_path), stats)


if __name__ == "__main__":
    main()

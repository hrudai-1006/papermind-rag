"""SQLite + FTS5 paper store and BM25 sparse retriever."""
from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import Iterable

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "between", "both",
    "but", "by", "can", "compare", "could", "describe", "did", "do", "does",
    "doing", "during", "each", "explain", "for", "from", "had", "has", "have",
    "how", "if", "in", "into", "is", "it", "its", "made", "make", "many", "may",
    "method", "methods", "more", "most", "much", "new", "not", "of", "on", "one",
    "only", "or", "other", "our", "out", "over", "paper", "papers", "propose",
    "proposed", "recent", "research", "say", "should", "show", "since", "so",
    "some", "study", "such", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "through", "to", "two", "under",
    "use", "used", "using", "very", "was", "way", "we", "were", "what", "when",
    "where", "which", "while", "who", "why", "will", "with", "work", "would",
})

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")


def ensure_db_ready(db_path: Path, gz_path: Path | None = None) -> Path:
    """Return path to an uncompressed SQLite DB, inflating .gz (or split .gz.part*) atomically."""
    if db_path.exists() and db_path.stat().st_size > 0:
        return db_path
    parts = sorted(db_path.parent.glob(f"{gz_path.name}.part*")) if gz_path is not None else []
    if gz_path is not None and (gz_path.exists() or parts):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".papers_", suffix=".db", dir=str(db_path.parent))
        os.close(fd)
        tmp_path = Path(tmp_name)
        tmp_gz: Path | None = None
        try:
            src_gz = gz_path
            if not src_gz.exists() and parts:
                fd2, tmp_gz_name = tempfile.mkstemp(prefix=".papers_", suffix=".gz", dir=str(db_path.parent))
                os.close(fd2)
                tmp_gz = Path(tmp_gz_name)
                with tmp_gz.open("wb") as out_gz:
                    for part in parts:
                        with part.open("rb") as pf:
                            shutil.copyfileobj(pf, out_gz, length=1024 * 1024)
                src_gz = tmp_gz
            with gzip.open(src_gz, "rb") as src, tmp_path.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            os.replace(tmp_path, db_path)
        finally:
            if tmp_gz is not None and tmp_gz.exists():
                tmp_gz.unlink(missing_ok=True)
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return db_path
    raise FileNotFoundError(f"Paper database not found at {db_path} (or {gz_path}). Run ingest.py first.")


def compress_db(db_path: Path, gz_path: Path, level: int = 9) -> int:
    """Write gzipped copy of db_path to gz_path and return compressed byte size."""
    tmp_path = gz_path.with_suffix(".gz.tmp")
    try:
        with db_path.open("rb") as src, gzip.open(tmp_path, "wb", compresslevel=level) as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        os.replace(tmp_path, gz_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return gz_path.stat().st_size


def extract_query_terms(query: str, max_terms: int = 16) -> list[str]:
    """Extract clean, deduplicated FTS5 search terms from a natural-language query."""
    raw = _TOKEN_RE.findall(query.lower())
    seen: set[str] = set()
    terms: list[str] = []
    for tok in raw:
        if tok in STOPWORDS or len(tok) < 2:
            continue
        if tok in seen:
            continue
        seen.add(tok)
        terms.append(tok)
        if len(terms) >= max_terms:
            break
    if not terms:
        # Fall back to any alphanumeric tokens >= 2 chars if stopwords ate everything.
        for tok in raw:
            if len(tok) >= 2 and tok not in seen:
                seen.add(tok)
                terms.append(tok)
                if len(terms) >= max_terms:
                    break
    return terms


def build_fts_query(query: str, max_terms: int = 16) -> str:
    """Build a safe SQLite FTS5 MATCH expression with OR semantics and BM25 ranking."""
    terms = extract_query_terms(query, max_terms=max_terms)
    if not terms:
        return ""
    # Quote every term so hyphens (e.g. gpt-4, few-shot) are treated as phrase literals
    # rather than FTS5 NOT operators.
    parts = [f'"{t}"' for t in terms]
    return " OR ".join(parts)


def create_database(db_path: Path, papers: list[dict]) -> None:
    """Create a fresh SQLite DB with external-content FTS5 index from paper dicts."""
    tmp_path = db_path.with_suffix(".db.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    conn = sqlite3.connect(str(tmp_path))
    try:
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA synchronous = OFF")
        conn.execute("PRAGMA page_size = 4096")

        conn.execute(
            """
            CREATE TABLE papers (
                id INTEGER PRIMARY KEY,
                arxiv_id TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL,
                abstract TEXT NOT NULL,
                authors TEXT NOT NULL,
                published TEXT NOT NULL,
                year INTEGER NOT NULL,
                primary_category TEXT NOT NULL,
                categories TEXT NOT NULL,
                pdf_url TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE VIRTUAL TABLE papers_fts USING fts5(
                title,
                abstract,
                authors,
                categories,
                content='papers',
                content_rowid='id',
                tokenize='porter unicode61 remove_diacritics 2'
            )
            """
        )

        rows = []
        for idx, p in enumerate(papers):
            cats = p["categories"]
            cat_str = " ".join(cats) if isinstance(cats, list) else str(cats)
            primary = p.get("primary_category") or (cats[0] if isinstance(cats, list) and cats else "cs.AI")
            published = str(p.get("published", ""))
            year = int(p.get("year") or (published[:4] if published[:4].isdigit() else 0))
            authors_json = json.dumps(p.get("authors", []), ensure_ascii=False)
            rows.append((
                idx,
                p["arxiv_id"],
                p["title"],
                p["abstract"],
                authors_json,
                published,
                year,
                primary,
                cat_str,
                p["pdf_url"],
            ))

        conn.executemany(
            """
            INSERT INTO papers (
                id, arxiv_id, title, abstract, authors,
                published, year, primary_category, categories, pdf_url
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.execute("INSERT INTO papers_fts(papers_fts) VALUES('rebuild')")
        conn.execute("INSERT INTO papers_fts(papers_fts) VALUES('optimize')")
        conn.execute("CREATE INDEX idx_papers_year ON papers(year)")
        conn.execute("CREATE INDEX idx_papers_primary_cat ON papers(primary_category)")
        conn.commit()
        conn.execute("VACUUM")
        conn.commit()
    finally:
        conn.close()

    os.replace(tmp_path, db_path)


def _row_to_doc(row: tuple) -> dict:
    doc_id, arxiv_id, title, abstract, authors_json, published, year, primary_cat, cats, pdf_url = row
    authors = json.loads(authors_json) if authors_json else []
    cat_list = cats.split() if cats else []
    return {
        "doc_id": int(doc_id),
        "chunk_id": f"{arxiv_id}__0",
        "arxiv_id": arxiv_id,
        "title": title,
        "abstract": abstract,
        "text": f"Title: {title}\nAbstract: {abstract}",
        "authors": authors,
        "published": published,
        "year": int(year),
        "primary_category": primary_cat,
        "categories": cat_list,
        "pdf_url": pdf_url,
    }


def _build_filter_clause(
    categories: Iterable[str] | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
    alias: str = "p",
) -> tuple[str, list]:
    clauses: list[str] = []
    params: list = []
    if year_min is not None:
        clauses.append(f"{alias}.year >= ?")
        params.append(int(year_min))
    if year_max is not None:
        clauses.append(f"{alias}.year <= ?")
        params.append(int(year_max))
    cats = [c.strip() for c in (categories or []) if c and c.strip()]
    if cats:
        cat_conds = []
        for c in cats:
            cat_conds.append(f"(' ' || {alias}.categories || ' ') LIKE ?")
            params.append(f"% {c} %")
        clauses.append("(" + " OR ".join(cat_conds) + ")")
    if not clauses:
        return "", []
    return " AND ".join(clauses), params


class PaperStore:
    """Read-only SQLite + FTS5 paper store."""

    def __init__(self, db_path: Path, gz_path: Path | None = None) -> None:
        resolved = ensure_db_ready(db_path, gz_path)
        self.db_path = resolved
        uri = f"file:{resolved.resolve().as_posix()}?mode=ro&immutable=1"
        self.conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        self.conn.execute("PRAGMA cache_size = -8000")  # ~8 MB page cache
        self._count: int | None = None
        self._years: tuple[int, int] | None = None
        self._categories: dict[str, int] | None = None

    def close(self) -> None:
        self.conn.close()

    def count(self) -> int:
        if self._count is None:
            row = self.conn.execute("SELECT COUNT(*) FROM papers").fetchone()
            self._count = int(row[0]) if row else 0
        return self._count

    def year_range(self) -> tuple[int, int]:
        if self._years is None:
            row = self.conn.execute("SELECT MIN(year), MAX(year) FROM papers WHERE year > 0").fetchone()
            self._years = (int(row[0]), int(row[1])) if row and row[0] else (2023, 2025)
        return self._years

    def category_counts(self) -> dict[str, int]:
        if self._categories is None:
            rows = self.conn.execute(
                "SELECT primary_category, COUNT(*) FROM papers GROUP BY primary_category ORDER BY COUNT(*) DESC"
            ).fetchall()
            self._categories = {str(k): int(v) for k, v in rows}
        return dict(self._categories)

    def has_filters(
        self,
        categories: Iterable[str] | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
    ) -> bool:
        clause, _ = _build_filter_clause(categories, year_min, year_max)
        return bool(clause)

    def allowed_ids(
        self,
        categories: Iterable[str] | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
    ) -> set[int] | None:
        clause, params = _build_filter_clause(categories, year_min, year_max, alias="p")
        if not clause:
            return None
        rows = self.conn.execute(f"SELECT p.id FROM papers p WHERE {clause}", params).fetchall()
        return {int(r[0]) for r in rows}

    def bm25_search(
        self,
        query: str,
        top_k: int = 40,
        categories: Iterable[str] | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        title_weight: float = 3.0,
        abstract_weight: float = 1.0,
    ) -> list[tuple[int, float]]:
        fts_query = build_fts_query(query)
        if not fts_query:
            return []
        filter_sql, filter_params = _build_filter_clause(categories, year_min, year_max, alias="p")
        where_extra = f" AND {filter_sql}" if filter_sql else ""
        sql = (
            "SELECT papers_fts.rowid, "
            f"-bm25(papers_fts, {float(title_weight)}, {float(abstract_weight)}, 0.5, 0.2) AS score "
            "FROM papers_fts "
            "JOIN papers p ON p.id = papers_fts.rowid "
            f"WHERE papers_fts MATCH ?{where_extra} "
            "ORDER BY score DESC "
            "LIMIT ?"
        )
        params = [fts_query, *filter_params, int(top_k)]
        rows = self.conn.execute(sql, params).fetchall()
        return [(int(r[0]), float(r[1])) for r in rows]

    def get_many(self, doc_ids: list[int]) -> dict[int, dict]:
        if not doc_ids:
            return {}
        placeholders = ",".join("?" for _ in doc_ids)
        rows = self.conn.execute(
            f"""
            SELECT id, arxiv_id, title, abstract, authors,
                   published, year, primary_category, categories, pdf_url
            FROM papers
            WHERE id IN ({placeholders})
            """,
            [int(i) for i in doc_ids],
        ).fetchall()
        return {int(r[0]): _row_to_doc(r) for r in rows}

    def get_by_arxiv_id(self, arxiv_id: str) -> dict | None:
        base = arxiv_id.split("v")[0] if re.match(r"^\d{4}\.\d{4,5}v\d+$", arxiv_id) else arxiv_id
        row = self.conn.execute(
            """
            SELECT id, arxiv_id, title, abstract, authors,
                   published, year, primary_category, categories, pdf_url
            FROM papers
            WHERE arxiv_id = ? OR arxiv_id = ?
            LIMIT 1
            """,
            (arxiv_id, base),
        ).fetchone()
        return _row_to_doc(row) if row else None

    def iter_all_texts(self, batch_size: int = 2000):
        offset = 0
        while True:
            rows = self.conn.execute(
                "SELECT id, arxiv_id, title, abstract, primary_category, year FROM papers ORDER BY id LIMIT ? OFFSET ?",
                (batch_size, offset),
            ).fetchall()
            if not rows:
                break
            yield rows
            offset += len(rows)

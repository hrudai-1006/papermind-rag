"""Layout- and table-aware PDF ingestion for messy financial reports.

Handles:
- Borderless and bordered financial tables (SEC 10-K, consolidated statements,
  Fed SEP tables): removes spacer columns, merges detached '$' signs, repairs
  kerning inside numbers (e.g. '96 ,169' -> '96,169'), attaches table title /
  unit notes / date column headers from immediately above the table bbox, and
  splits tall tables while repeating the header row.
- Vector chart / figure regions: extracts Figure/Chart captions, labels, and
  Source/Note lines on pages containing vector drawings or embedded images.
- Prose blocks outside table bboxes: strips repeating headers/footers, repairs
  hyphenated line breaks, tracks section headings, and chunks with overlap.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import re
import time
from pathlib import Path

import faiss
import numpy as np
import pymupdf
import torch
from sentence_transformers import SentenceTransformer

import config as cfg
from db import create_database

_WS_RE = re.compile(r"\s+")
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])-\s*\n\s*([a-z])")
_NUM_KERN_RE = re.compile(r"(\d)\s+([.,])\s*(\d)")
_FIG_CAPTION_RE = re.compile(
    r"^(?:Figure|Chart|Exhibit|Box)\s+\d+(?:\.\d+)?[.:]?\s+.*$",
    re.IGNORECASE | re.MULTILINE,
)
_TABLE_CAPTION_RE = re.compile(
    r"(?:Table|Schedule)\s+\d+(?:\.\d+)?[.:]?.*$",
    re.IGNORECASE,
)
_DATE_HDR_RE = re.compile(
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Q[1-4]|FY\s?\d{2,4}|20\d{2}|"
    r"Three Months|Twelve Months|Six Months|Nine Months|Year Ended|As of)",
    re.IGNORECASE,
)
_UNIT_RE = re.compile(
    r"\(\s*(?:in\s+(?:millions|billions|thousands)|percent|dollars|except\s+per\s+share)[^)]*\)",
    re.IGNORECASE,
)
_NUMERIC_CELL_RE = re.compile(r"^[\$\(\-\+—–]?\s*\d[\d,.\)]*%?$")

# Human-readable metadata for bundled public financial filings.
KNOWN_DOCS = {
    "apple_fy24_q4_statements.pdf": {
        "title": "Apple Inc. FY2024 Q4 Consolidated Financial Statements",
        "issuer": "Apple Inc.",
        "year": 2024,
        "published": "2024-11-01",
        "category": "fin.filing",
        "url": "https://www.apple.com/newsroom/pdfs/fy2024-q4/FY24_Q4_Consolidated_Financial_Statements.pdf",
    },
    "nvidia_fy25_10k.pdf": {
        "title": "NVIDIA Corporation FY2025 Form 10-K Annual Report",
        "issuer": "NVIDIA Corporation",
        "year": 2025,
        "published": "2025-02-26",
        "category": "fin.10k",
        "url": "https://s201.q4cdn.com/141608511/files/doc_financials/2025/q4/177440d5-3b32-4185-8cc8-95500a9dc783.pdf",
    },
    "fed_mpr_2025.pdf": {
        "title": "Federal Reserve Monetary Policy Report (June 2025)",
        "issuer": "Federal Reserve Board",
        "year": 2025,
        "published": "2025-06-20",
        "category": "fin.macro",
        "url": "https://www.federalreserve.gov/monetarypolicy/files/20250620_mprfullreport.pdf",
    },
    "fed_fsr_2024.pdf": {
        "title": "Federal Reserve Financial Stability Report (November 2024)",
        "issuer": "Federal Reserve Board",
        "year": 2024,
        "published": "2024-11-22",
        "category": "fin.macro",
        "url": "https://www.federalreserve.gov/publications/files/financial-stability-report-20241122.pdf",
    },
}


def clean_pdf_text(text: str) -> str:
    if not text:
        return ""
    s = text.replace("\xa0", " ").replace("\u200b", "").replace("\uf0b7", " ")
    s = _HYPHEN_BREAK_RE.sub(r"\1\2", s)
    s = _NUM_KERN_RE.sub(r"\1\2\3", s)
    return _WS_RE.sub(" ", s).strip()


def clean_cell(val: str | None) -> str:
    if val is None:
        return ""
    s = clean_pdf_text(str(val).replace("\n", " "))
    # Normalize space between '$' or '(' and digits.
    s = re.sub(r"\$\s+(?=\d)", "$", s)
    s = re.sub(r"\(\s+(?=\d|\$)", "(", s)
    s = re.sub(r"(?<=\d)\s+\)", ")", s)
    s = s.replace("|", "/")
    return s.strip()


def _merge_currency_cells(row: list[str]) -> list[str]:
    """Merge standalone '$'/'('/')' cells into adjacent numeric cells."""
    out: list[str] = []
    i = 0
    while i < len(row):
        cur = row[i]
        nxt = row[i + 1] if i + 1 < len(row) else ""
        if cur in ("$", "($", "(") and nxt:
            out.append(f"{cur}{nxt}")
            i += 2
        elif cur and nxt == ")":
            out.append(f"{cur})")
            i += 2
        else:
            out.append(cur)
            i += 1
    return out


def _collapse_empty_columns(rows: list[list[str]]) -> list[list[str]]:
    if not rows:
        return []
    width = max(len(r) for r in rows)
    padded = [r + [""] * (width - len(r)) for r in rows]
    keep_cols: list[int] = []
    for c in range(width):
        non_empty = sum(1 for r in padded if r[c].strip())
        if non_empty >= 1:
            # Drop spacer columns that are purely empty or repeated '$' that got merged.
            keep_cols.append(c)
    if not keep_cols:
        return []
    cleaned = [[r[c] for c in keep_cols] for r in padded]
    # Remove columns that are ONLY currency markers if still left dangling.
    merged_rows = [_merge_currency_cells(r) for r in cleaned]
    max_w = max(len(r) for r in merged_rows)
    if any(sum(1 for c in r if c.strip()) < max_w for r in merged_rows):
        compact = [[c for c in r if c.strip()] for r in merged_rows]
        non_empty_lens = {len(r) for r in compact if r}
        if len(non_empty_lens) == 1:
            return [r for r in compact if r]
    p2 = [r + [""] * (max_w - len(r)) for r in merged_rows]
    keep2 = [c for c in range(max_w) if any(r[c].strip() for r in p2)]
    return [[r[c] for c in keep2] for r in p2 if any(r[c].strip() for c in keep2)]


def _split_collapsed_numeric_row(row: list[str], target_cols: int) -> list[str]:
    """Fix messy tables where a row collapsed into column 0 (e.g. 'Equities 64,379 20.5 8.7')."""
    non_empty = [c for c in row if c.strip()]
    if len(non_empty) != 1 or target_cols < 3:
        return row
    text = non_empty[0].strip()
    tokens = text.split()
    n_num = target_cols - 1
    if len(tokens) <= n_num:
        return row
    tail = tokens[-n_num:]
    if all(_NUMERIC_CELL_RE.match(t) for t in tail):
        label = " ".join(tokens[:-n_num]).strip()
        if label:
            return [label, *tail]
    return row


def _rows_to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    fixed = [_split_collapsed_numeric_row(r, width) for r in rows]
    norm = [r + [""] * (width - len(r)) for r in fixed]
    hdr = "| " + " | ".join(norm[0]) + " |"
    sep = "| " + " | ".join(["---"] * width) + " |"
    body = ["| " + " | ".join(r) + " |" for r in norm[1:]]
    return "\n".join([hdr, sep, *body])


def _extract_table_context_above(page: pymupdf.Page, bbox, min_top: float = 0.0) -> str:
    """Grab title, units note, and date/column headers immediately above a table bbox."""
    x0, y0, x1, _ = bbox
    clip = pymupdf.Rect(max(0, x0 - 40), max(min_top, y0 - 165), page.rect.width, y0 + 2)
    lines = [clean_pdf_text(ln) for ln in page.get_text("text", clip=clip).splitlines()]
    lines = [ln for ln in lines if ln and ln.lower() != "table of contents"]
    if not lines:
        return ""
    # Walk upward from bottom keeping title, unit notes, date headers, and table captions.
    kept: list[str] = []
    for ln in reversed(lines[-16:]):
        if len(ln) > 160 and not _TABLE_CAPTION_RE.search(ln):
            break
        kept.append(ln)
        if (
            _TABLE_CAPTION_RE.search(ln)
            or "Consolidated Statements" in ln
            or "Consolidated Balance" in ln
            or "Condensed Consolidated" in ln
        ):
            break
        if len(kept) >= 14:
            break
    kept.reverse()
    return " | ".join(kept)


def _rect_overlaps(a, b, tol: float = 2.0) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 <= bx0 + tol or bx1 <= ax0 + tol or ay1 <= by0 + tol or by1 <= ay0 + tol)


def _find_repeating_headers_footers(doc: pymupdf.Document) -> set[str]:
    if len(doc) < 6:
        return set()
    counts: collections.Counter[str] = collections.Counter()
    sample = list(doc)[: min(len(doc), 40)]
    for pg in sample:
        h = pg.rect.height
        blocks = pg.get_text("blocks")
        for b in blocks:
            x0, y0, x1, y1, txt, *_ = b
            if y0 < h * 0.08 or y1 > h * 0.92:
                norm = clean_pdf_text(txt)
                norm_key = re.sub(r"\d+", "#", norm)
                if 2 <= len(norm_key) <= 90:
                    counts[norm_key] += 1
    cutoff = max(4, int(len(sample) * 0.35))
    return {k for k, v in counts.items() if v >= cutoff}


def _looks_like_heading(text: str) -> bool:
    s = text.strip()
    if len(s) < 4 or len(s) > 95:
        return False
    if s.endswith(".") and not re.match(r"^(?:Item|Part|Note|Section)\s+\d+", s, re.I):
        return False
    if re.match(r"^(?:Item|Part|Note|Section)\s+\d+", s, re.I):
        return True
    words = s.split()
    if len(words) <= 10 and (s.isupper() or s[0].isupper()):
        alpha = sum(ch.isalpha() for ch in s)
        if alpha >= 4 and not re.match(r"^[\d$,.%()\- ]+$", s):
            return True
    return False


def _chunk_prose(text: str, max_words: int = 220, overlap: int = 45) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text] if len(words) >= 20 else []
    chunks: list[str] = []
    step = max(max_words - overlap, 40)
    for start in range(0, len(words), step):
        piece = " ".join(words[start:start + max_words]).strip()
        if len(piece.split()) >= 25:
            chunks.append(piece)
        if start + max_words >= len(words):
            break
    return chunks


def _extract_figure_chunks(
    page: pymupdf.Page,
    page_num: int,
    doc_meta: dict,
    source_file: str,
    section: str,
) -> list[dict]:
    """Extract searchable captions, axis/legend hints, and source notes on chart pages."""
    drawings = len(page.get_drawings())
    images = len(page.get_images())
    if drawings < 25 and images == 0:
        return []
    full = page.get_text("text")
    if not full:
        return []
    lines = [clean_pdf_text(ln) for ln in full.splitlines() if clean_pdf_text(ln)]
    if not lines:
        return []

    out: list[dict] = []
    # Find numbered Figure / Chart / Exhibit / Box captions.
    for i, ln in enumerate(lines):
        if not _FIG_CAPTION_RE.match(ln):
            continue
        # Avoid pure prose cross-references that end mid-sentence unless short title.
        if len(ln) > 180:
            continue
        # Collect nearby short labels/subtitles/source lines (next ~10 lines until prose paragraph).
        extras: list[str] = [ln]
        for nxt in lines[i + 1: i + 12]:
            if _FIG_CAPTION_RE.match(nxt) and nxt != ln:
                break
            if len(nxt) > 220 and not nxt.lower().startswith(("source:", "note:")):
                break
            extras.append(nxt)
            if nxt.lower().startswith("source:"):
                break
        body = " | ".join(extras)
        if len(body) < 30:
            continue
        cid = f"{source_file}__p{page_num}_fig{len(out)}"
        out.append({
            "arxiv_id": cid,
            "title": f"{doc_meta['title']} — {ln[:90]} (p.{page_num})",
            "abstract": f"[Figure/Chart | Page {page_num} | Section: {section}]\n{body}",
            "authors": [doc_meta["issuer"]],
            "published": doc_meta["published"],
            "year": doc_meta["year"],
            "primary_category": "figure",
            "categories": ["figure", doc_meta["category"], Path(source_file).stem],
            "pdf_url": doc_meta["url"] + f"#page={page_num}",
        })
    return out


def parse_pdf(
    pdf_path: Path,
    meta_override: dict | None = None,
    max_pages: int = 200,
) -> tuple[list[dict], dict]:
    """Parse a messy PDF into table, figure, and prose chunks ready for hybrid indexing."""
    source_file = pdf_path.name
    doc_meta = meta_override or KNOWN_DOCS.get(source_file, {
        "title": pdf_path.stem.replace("_", " ").title(),
        "issuer": "Uploaded PDF",
        "year": dt.date.today().year,
        "published": dt.date.today().isoformat(),
        "category": "fin.upload",
        "url": f"/uploads/{source_file}",
    })

    doc = pymupdf.open(str(pdf_path))
    n_pages = min(len(doc), max_pages)
    noise = _find_repeating_headers_footers(doc)

    chunks: list[dict] = []
    counts = {"prose": 0, "table": 0, "figure": 0}
    current_section = "Overview"

    for p_idx in range(n_pages):
        pg = doc[p_idx]
        page_num = p_idx + 1
        page_h = pg.rect.height
        table_bboxes: list[tuple[float, float, float, float]] = []

        # 1) Tables via PyMuPDF find_tables (catches both bordered and borderless SEC tables).
        try:
            tf = pg.find_tables()
            found_tables = tf.tables
        except Exception:
            found_tables = []

        t_seen = 0
        for tab in found_tables:
            try:
                raw_rows = tab.extract()
            except Exception:
                continue
            if not raw_rows or len(raw_rows) < 2:
                continue
            cleaned_rows = [[clean_cell(c) for c in r] for r in raw_rows]
            collapsed = _collapse_empty_columns(cleaned_rows)
            if len(collapsed) < 2 or max(len(r) for r in collapsed) < 2:
                continue
            # Filter false-positive prose boxes with very few numeric cells unless multi-column.
            flat_cells = [c for r in collapsed for c in r if c]
            if len(flat_cells) < 4:
                continue
            if max(len(r) for r in collapsed) == 2 and sum(len(c) for c in flat_cells) / max(len(flat_cells), 1) > 120:
                continue

            table_bboxes.append(tuple(tab.bbox))
            ctx_hdr = _extract_table_context_above(pg, tab.bbox)
            # Determine table title from context above or first cell.
            short_title = (ctx_hdr.split(" | ")[0][:85] if ctx_hdr else collapsed[0][0][:85]) or f"Table p.{page_num}"

            # Split tall tables by row window while repeating header row + context line.
            header_row = collapsed[0]
            body_rows = collapsed[1:]
            win = 20
            for part_idx, start in enumerate(range(0, max(len(body_rows), 1), win)):
                slice_rows = [header_row] + body_rows[start:start + win]
                md = _rows_to_markdown(slice_rows)
                part_tag = f" (part {part_idx + 1})" if len(body_rows) > win else ""
                prefix = f"[Table | Page {page_num}{part_tag} | Section: {current_section}]"
                if ctx_hdr:
                    prefix += f"\nContext: {ctx_hdr}"
                abstract = f"{prefix}\n{md}"
                cid = f"{Path(source_file).stem}__p{page_num}_t{t_seen}_{part_idx}"
                chunks.append({
                    "arxiv_id": cid,
                    "title": f"{doc_meta['title']} — {short_title}{part_tag} (p.{page_num})",
                    "abstract": abstract,
                    "authors": [doc_meta["issuer"]],
                    "published": doc_meta["published"],
                    "year": doc_meta["year"],
                    "primary_category": "table",
                    "categories": ["table", doc_meta["category"], Path(source_file).stem],
                    "pdf_url": doc_meta["url"] + f"#page={page_num}",
                })
                counts["table"] += 1
            t_seen += 1

        # 2) Figure / Chart captions and metadata.
        fig_chunks = _extract_figure_chunks(pg, page_num, doc_meta, source_file, current_section)
        for fc in fig_chunks:
            fc["arxiv_id"] = f"{Path(source_file).stem}__p{page_num}_fig{counts['figure']}"
            chunks.append(fc)
            counts["figure"] += 1

        # 3) Prose blocks outside table regions.
        blocks = pg.get_text("blocks")
        blocks.sort(key=lambda b: (round(b[1] / 12), b[0]))
        prose_parts: list[str] = []
        for b in blocks:
            x0, y0, x1, y1, txt, *_ = b
            if b[6] != 0:  # non-text block (image)
                continue
            if y0 < page_h * 0.05 or y1 > page_h * 0.94:
                norm_key = re.sub(r"\d+", "#", clean_pdf_text(txt))
                if norm_key in noise or re.match(r"^#+$", norm_key):
                    continue
            if any(_rect_overlaps((x0, y0, x1, y1), tb) for tb in table_bboxes):
                continue
            raw_clean = clean_pdf_text(txt)
            if not raw_clean or raw_clean.lower() == "table of contents":
                continue
            if re.sub(r"\d+", "#", raw_clean) in noise:
                continue
            if _looks_like_heading(raw_clean) and len(raw_clean) < 85:
                current_section = raw_clean
                prose_parts.append(raw_clean)
            else:
                prose_parts.append(raw_clean)

        page_prose = "\n".join(prose_parts)
        for pc_idx, piece in enumerate(_chunk_prose(page_prose)):
            cid = f"{Path(source_file).stem}__p{page_num}_s{pc_idx}"
            chunks.append({
                "arxiv_id": cid,
                "title": f"{doc_meta['title']} — {current_section[:80]} (p.{page_num})",
                "abstract": f"[Prose | Page {page_num} | Section: {current_section}]\n{piece}",
                "authors": [doc_meta["issuer"]],
                "published": doc_meta["published"],
                "year": doc_meta["year"],
                "primary_category": "prose",
                "categories": ["prose", doc_meta["category"], Path(source_file).stem],
                "pdf_url": doc_meta["url"] + f"#page={page_num}",
            })
            counts["prose"] += 1

    doc.close()
    stats = {
        "file": source_file,
        "title": doc_meta["title"],
        "pages": n_pages,
        "chunks": len(chunks),
        **counts,
    }
    return chunks, stats


def build_finance_index(
    pdf_dir: Path,
    db_path: Path,
    index_path: Path,
    manifest_path: Path,
    embed_model: str = cfg.EMBED_MODEL,
) -> dict:
    t0 = time.perf_counter()
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir}")

    all_chunks: list[dict] = []
    doc_stats: list[dict] = []
    for p in pdfs:
        chunks, st = parse_pdf(p)
        print(f"Parsed {p.name:34s} -> {st['pages']:3d} pp | {st['chunks']:4d} chunks (table={st['table']}, fig={st['figure']}, prose={st['prose']})")
        all_chunks.extend(chunks)
        doc_stats.append(st)

    create_database(db_path, all_chunks)
    print(f"Built finance SQLite FTS5 DB -> {db_path} ({db_path.stat().st_size / 1e6:.2f} MB)")

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    model = SentenceTransformer(embed_model, device=device, model_kwargs={"torch_dtype": dtype} if device == "mps" else {})
    model.max_seq_length = 384
    texts = [f"Title: {c['title']}\nAbstract: {c['abstract']}" for c in all_chunks]
    emb = model.encode(texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    emb = np.ascontiguousarray(emb, dtype="float32")
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-12)

    # Finance index is small (<10k chunks), so exact IndexFlatIP is fast & ~1-3 MB.
    idx = faiss.IndexFlatIP(emb.shape[1])
    idx.add(emb)
    faiss.write_index(idx, str(index_path))

    manifest = {
        "corpus_size": len(all_chunks),
        "documents": doc_stats,
        "chunk_types": {
            "table": sum(d["table"] for d in doc_stats),
            "figure": sum(d["figure"] for d in doc_stats),
            "prose": sum(d["prose"] for d in doc_stats),
        },
        "embed_model": embed_model,
        "embed_dim": int(emb.shape[1]),
        "index_type": "flat",
        "faiss_bytes": index_path.stat().st_size,
        "db_bytes": db_path.stat().st_size,
        "build_time_s": round(time.perf_counter() - t0, 2),
        "built_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Built finance FAISS index ({idx.ntotal} vectors, {index_path.stat().st_size / 1e6:.2f} MB) in {manifest['build_time_s']}s")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse financial PDFs and build SQLite FTS5 + FAISS index.")
    parser.add_argument("--pdf-dir", type=str, default=str(cfg.DATA_DIR / "financial_pdfs"))
    parser.add_argument("--db", type=str, default=str(cfg.INDEX_DIR / "finance.db"))
    parser.add_argument("--index", type=str, default=str(cfg.INDEX_DIR / "finance.index"))
    parser.add_argument("--manifest", type=str, default=str(cfg.INDEX_DIR / "finance_manifest.json"))
    args = parser.parse_args()
    build_finance_index(
        Path(args.pdf_dir),
        Path(args.db),
        Path(args.index),
        Path(args.manifest),
    )


if __name__ == "__main__":
    main()

"""Ingest 30k ArXiv AI/ML papers into SQLite FTS5 + compressed FAISS index."""
from __future__ import annotations

import argparse
import ast
import collections
import datetime as dt
import hashlib
import html
import json
import re
import time
from pathlib import Path

import faiss
import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer

import config as cfg
from db import compress_db, create_database

_WS_RE = re.compile(r"\s+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CODE_RE = re.compile(r"\(([A-Za-z\-]+\.[A-Za-z\-]+)\)")
_DATE_RE = re.compile(r"(\d{1,2})\s+([A-Za-z]{3})\s+(\d{4})")
_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def clean_text(text: str | None) -> str:
    if not text:
        return ""
    s = html.unescape(str(text))
    s = _HTML_TAG_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def parse_authors(raw) -> list[str]:
    if isinstance(raw, list):
        names = [clean_text(a) for a in raw]
    elif isinstance(raw, str):
        s = raw.strip()
        if s.startswith("["):
            try:
                parsed = ast.literal_eval(s)
                names = [clean_text(a) for a in parsed] if isinstance(parsed, list) else [clean_text(s)]
            except (ValueError, SyntaxError):
                names = [clean_text(p) for p in s.split(",")]
        else:
            names = [clean_text(p) for p in s.split(",")]
    else:
        names = []
    return [n for n in names if n][:6]


def parse_published(raw: str | None, fallback_year: int | str | None = None) -> tuple[str, int]:
    s = clean_text(raw)
    m = _DATE_RE.search(s)
    if m:
        day, mon_s, yr_s = int(m.group(1)), m.group(2).lower(), int(m.group(3))
        mon = _MONTHS.get(mon_s, 1)
        try:
            d = dt.date(yr_s, mon, min(day, 28 if mon == 2 else 30 if mon in (4, 6, 9, 11) else 31))
            return d.isoformat(), yr_s
        except ValueError:
            pass
    if fallback_year and str(fallback_year).isdigit():
        yr = int(fallback_year)
        return f"{yr:04d}-01-01", yr
    return "2024-01-01", 2024


def parse_categories(subjects: str | None, primary_code: str | None) -> tuple[str, list[str]]:
    codes = _CODE_RE.findall(subjects or "")
    primary = clean_text(primary_code)
    seen: set[str] = set()
    ordered: list[str] = []
    for c in ([primary] if primary else []) + codes:
        if c and c not in seen:
            seen.add(c)
            ordered.append(c)
    if not ordered:
        ordered = ["cs.AI"]
    return ordered[0], ordered


def base_arxiv_id(arxiv_id: str) -> str:
    s = clean_text(arxiv_id)
    return re.sub(r"v\d+$", "", s)


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def load_hf_papers(limit: int, seed: int) -> list[dict]:
    print(f"Downloading {cfg.HF_DATASET_ID}/{cfg.HF_DATASET_FILE}...")
    path = hf_hub_download(
        repo_id=cfg.HF_DATASET_ID,
        filename=cfg.HF_DATASET_FILE,
        repo_type="dataset",
    )
    cols = ["arxiv_id", "primary_code", "submission_year", "subjects", "title", "authors", "submission_date", "abstract"]
    table = pq.read_table(path, columns=cols)
    rows_by_bucket: dict[str, list[dict]] = collections.defaultdict(list)
    seen_ids: set[str] = set()
    seen_titles: set[str] = set()

    data = table.to_pydict()
    n = table.num_rows
    for i in range(n):
        aid = base_arxiv_id(data["arxiv_id"][i] or "")
        if not aid or aid in seen_ids:
            continue
        title = clean_text(data["title"][i])
        abstract = clean_text(data["abstract"][i])
        if len(title) < 8 or len(abstract) < 200 or len(abstract) > 4500:
            continue
        tnorm = normalize_title(title)
        if not tnorm or tnorm in seen_titles:
            continue

        primary, categories = parse_categories(data["subjects"][i], data["primary_code"][i])
        published, year = parse_published(data["submission_date"][i], data["submission_year"][i])
        authors = parse_authors(data["authors"][i])
        seen_ids.add(aid)
        seen_titles.add(tnorm)

        paper = {
            "arxiv_id": aid,
            "title": title,
            "abstract": abstract,
            "authors": authors,
            "published": published,
            "year": year,
            "primary_category": primary,
            "categories": categories,
            "pdf_url": f"https://arxiv.org/pdf/{aid}",
        }
        # Tag cs.CL papers separately so NLP is well-represented in the stratified sample.
        bucket = "cs.CL" if "cs.CL" in categories else primary
        rows_by_bucket[bucket].append(paper)

    rng = np.random.default_rng(seed)
    # Balanced quotas summing to 30,000 when available; remainder fills proportionally.
    quotas = {
        "cs.CL": min(len(rows_by_bucket["cs.CL"]), int(limit * 0.19)),
        "cs.AI": int(limit * 0.24),
        "cs.LG": int(limit * 0.28),
        "cs.CV": int(limit * 0.23),
        "stat.ML": int(limit * 0.06),
    }

    selected: list[dict] = []
    leftover: list[dict] = []
    for bucket, items in sorted(rows_by_bucket.items()):
        perm = rng.permutation(len(items))
        shuffled = [items[int(j)] for j in perm]
        q = min(quotas.get(bucket, 0), len(shuffled))
        selected.extend(shuffled[:q])
        leftover.extend(shuffled[q:])

    if len(selected) < limit:
        perm = rng.permutation(len(leftover))
        need = limit - len(selected)
        selected.extend(leftover[int(j)] for j in perm[:need])
    elif len(selected) > limit:
        perm = rng.permutation(len(selected))
        selected = [selected[int(j)] for j in perm[:limit]]

    # Sort deterministically by (published desc, arxiv_id desc) for clean IDs.
    selected.sort(key=lambda p: (p["published"], p["arxiv_id"]), reverse=True)
    return selected


def load_arxiv_api_papers(limit: int) -> list[dict]:
    import arxiv

    client = arxiv.Client(page_size=100, delay_seconds=3, num_retries=3)
    search = arxiv.Search(
        query="cat:cs.AI OR cat:cs.LG OR cat:cs.CL OR cat:cs.CV",
        max_results=limit,
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )
    papers: list[dict] = []
    seen: set[str] = set()
    for r in client.results(search):
        aid = base_arxiv_id(r.get_short_id())
        if aid in seen:
            continue
        seen.add(aid)
        cats = list(r.categories) if r.categories else ["cs.AI"]
        papers.append({
            "arxiv_id": aid,
            "title": clean_text(r.title),
            "abstract": clean_text(r.summary),
            "authors": [clean_text(a.name) for a in r.authors[:6]],
            "published": r.published.strftime("%Y-%m-%d"),
            "year": int(r.published.year),
            "primary_category": cats[0],
            "categories": cats,
            "pdf_url": f"https://arxiv.org/pdf/{aid}",
        })
    return papers


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def embed_papers(papers: list[dict], model_name: str, batch_size: int = 128) -> tuple[np.ndarray, float]:
    device = pick_device()
    print(f"Embedding {len(papers):,} papers with {model_name} on {device} (batch_size={batch_size})...")
    model = SentenceTransformer(model_name, device=device)
    texts = [f"Title: {p['title']}\nAbstract: {p['abstract']}" for p in papers]
    t0 = time.perf_counter()
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    elapsed = time.perf_counter() - t0
    emb = np.ascontiguousarray(emb, dtype="float32")
    print(f"Embedded shape={emb.shape} in {elapsed:.1f}s ({len(papers)/elapsed:.1f} papers/s)")
    return emb, elapsed


def build_faiss_index(emb: np.ndarray, index_type: str = "sq8") -> faiss.Index:
    d = emb.shape[1]
    if index_type == "flat":
        idx = faiss.IndexFlatIP(d)
        idx.add(emb)
        return idx
    if index_type == "sq8":
        idx = faiss.IndexScalarQuantizer(d, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
        idx.train(emb)
        idx.add(emb)
        return idx
    if index_type == "ivf_sq8":
        nlist = 256
        quantizer = faiss.IndexFlatIP(d)
        idx = faiss.IndexIVFScalarQuantizer(
            quantizer, d, nlist, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT
        )
        idx.train(emb)
        idx.add(emb)
        idx.nprobe = cfg.FAISS_NPROBE
        return idx
    if index_type == "hnsw_sq8":
        idx = faiss.IndexHNSWSQ(d, faiss.ScalarQuantizer.QT_8bit, 32, faiss.METRIC_INNER_PRODUCT)
        idx.hnsw.efConstruction = 200
        idx.hnsw.efSearch = cfg.FAISS_EF_SEARCH
        idx.train(emb)
        idx.add(emb)
        return idx
    if index_type == "ivf_pq":
        nlist = 256
        quantizer = faiss.IndexFlatIP(d)
        idx = faiss.IndexIVFPQ(quantizer, d, nlist, 48, 8, faiss.METRIC_INNER_PRODUCT)
        idx.train(emb)
        idx.add(emb)
        idx.nprobe = cfg.FAISS_NPROBE
        return idx
    raise ValueError(f"Unknown index_type: {index_type}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PaperMind SQLite FTS5 + FAISS index.")
    parser.add_argument("--source", choices=["hf", "arxiv"], default="hf")
    parser.add_argument("--limit", type=int, default=cfg.CORPUS_SIZE)
    parser.add_argument("--seed", type=int, default=cfg.INGEST_SEED)
    parser.add_argument("--model", type=str, default=cfg.EMBED_MODEL)
    parser.add_argument("--index-type", choices=["flat", "sq8", "ivf_sq8", "hnsw_sq8", "ivf_pq"], default="sq8")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--save-emb", type=str, default="", help="Optional path to cache float32 embeddings (.npy).")
    parser.add_argument("--load-emb", type=str, default="", help="Reuse cached embeddings (.npy) if DB already exists.")
    parser.add_argument("--compress-db", action="store_true", help="Also write gzipped papers.db.gz.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    if args.source == "hf":
        papers = load_hf_papers(args.limit, args.seed)
    else:
        papers = load_arxiv_api_papers(args.limit)

    print(f"Selected {len(papers):,} unique papers.")
    year_counts = dict(sorted(collections.Counter(p["year"] for p in papers).items()))
    prim_counts = dict(collections.Counter(p["primary_category"] for p in papers).most_common())
    cs_cl_count = sum(1 for p in papers if "cs.CL" in p["categories"])
    print(f"Years: {year_counts}")
    print(f"Primary categories: {prim_counts}")
    print(f"Papers tagged cs.CL (primary or cross-listed): {cs_cl_count:,}")

    create_database(cfg.PAPERS_DB, papers)
    db_bytes = cfg.PAPERS_DB.stat().st_size
    print(f"Built SQLite FTS5 DB -> {cfg.PAPERS_DB} ({db_bytes / 1e6:.2f} MB)")

    gz_bytes = None
    if args.compress_db:
        gz_bytes = compress_db(cfg.PAPERS_DB, cfg.PAPERS_DB_GZ)
        print(f"Compressed DB -> {cfg.PAPERS_DB_GZ} ({gz_bytes / 1e6:.2f} MB)")

    if args.load_emb and Path(args.load_emb).exists():
        emb = np.load(args.load_emb)
        embed_s = 0.0
        print(f"Loaded cached embeddings from {args.load_emb}: {emb.shape}")
    else:
        emb, embed_s = embed_papers(papers, args.model, batch_size=args.batch_size)
        if args.save_emb:
            Path(args.save_emb).parent.mkdir(parents=True, exist_ok=True)
            np.save(args.save_emb, emb)
            print(f"Saved float32 embeddings -> {args.save_emb}")

    t_idx = time.perf_counter()
    index = build_faiss_index(emb, args.index_type)
    faiss.write_index(index, str(cfg.FAISS_INDEX))
    idx_build_s = time.perf_counter() - t_idx
    idx_bytes = cfg.FAISS_INDEX.stat().st_size
    fp32_bytes = int(emb.nbytes)
    print(
        f"Built FAISS ({args.index_type}, {index.ntotal:,} vectors) -> {cfg.FAISS_INDEX} "
        f"({idx_bytes / 1e6:.2f} MB, {fp32_bytes / idx_bytes:.2f}x smaller than fp32) in {idx_build_s:.2f}s"
    )

    manifest = {
        "corpus_size": len(papers),
        "source": f"{cfg.HF_DATASET_ID}/{cfg.HF_DATASET_FILE}" if args.source == "hf" else "arxiv-api",
        "seed": args.seed,
        "year_counts": year_counts,
        "primary_categories": prim_counts,
        "cs_cl_tagged": cs_cl_count,
        "date_range": [min(p["published"] for p in papers), max(p["published"] for p in papers)],
        "embed_model": args.model,
        "embed_dim": int(emb.shape[1]),
        "embed_time_s": round(embed_s, 2),
        "index_type": args.index_type,
        "index_build_s": round(idx_build_s, 2),
        "faiss_bytes": idx_bytes,
        "fp32_raw_bytes": fp32_bytes,
        "compression_ratio": round(fp32_bytes / idx_bytes, 2),
        "db_bytes": db_bytes,
        "db_gz_bytes": gz_bytes,
        "total_build_s": round(time.perf_counter() - t_start, 2),
        "faiss_sha256": sha256_file(cfg.FAISS_INDEX),
        "db_sha256": sha256_file(cfg.PAPERS_DB),
        "built_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    cfg.MANIFEST_JSON.write_text(json.dumps(manifest, indent=2))
    print(f"Wrote manifest -> {cfg.MANIFEST_JSON}")


if __name__ == "__main__":
    main()

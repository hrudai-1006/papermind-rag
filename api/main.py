"""PaperMind FastAPI backend: multi-collection hybrid RAG + live PDF ingestion."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import config as cfg
import faiss
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from db import create_database
from llm import LLM, validate_citations
from pdf_ingest import parse_pdf
from rag import REFUSAL, RagPipeline
from retriever import Retriever

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB safety cap
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_INDEX_LOCK = threading.Lock()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=600)
    collection: Literal["arxiv", "finance"] = "arxiv"
    mode: Literal["hybrid_rerank", "hybrid", "dense", "sparse"] = "hybrid_rerank"
    top_k: int = Field(default=cfg.FUSED_TOP_K, ge=5, le=50)
    rerank: bool = True
    categories: list[str] | None = None
    year_min: int | None = None
    year_max: int | None = None
    history: list[dict] = Field(default_factory=list)


class CompareRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=600)
    collection: Literal["arxiv", "finance"] = "finance"
    top_k: int = Field(default=cfg.FUSED_TOP_K, ge=5, le=50)
    categories: list[str] | None = None
    year_min: int | None = None
    year_max: int | None = None


class AppState:
    pipelines: dict[str, RagPipeline] = {}
    shared_embedder = None
    shared_reranker = None
    llm: LLM | None = None
    loaded_at: float = 0.0


state = AppState()


def _load_pipeline(name: str, db_path: Path, index_path: Path, gz_path: Path | None = None) -> RagPipeline | None:
    if not index_path.exists():
        return None
    has_gz = bool(gz_path and (gz_path.exists() or any(db_path.parent.glob(f"{gz_path.name}.part*"))))
    if not db_path.exists() and not has_gz:
        return None
    # Share the loaded encoder & cross-encoder weights across collections to cut RAM in half.
    ret = Retriever(
        db_path=db_path,
        gz_path=gz_path,
        index_path=index_path,
        load_embedder=(state.shared_embedder is None),
        lazy_reranker=True,
    )
    if state.shared_embedder is None:
        state.shared_embedder = ret.embedder
    else:
        ret.embedder = state.shared_embedder
    if state.shared_reranker is not None:
        ret.reranker = state.shared_reranker
    else:
        state.shared_reranker = ret._ensure_reranker()
    if state.llm is None:
        state.llm = LLM(encode_fn=ret.encode_texts)
    return RagPipeline(ret, state.llm)


def init_pipelines() -> None:
    if state.pipelines:
        return
    t0 = time.perf_counter()
    arxiv_pipe = _load_pipeline("arxiv", cfg.PAPERS_DB, cfg.FAISS_INDEX, cfg.PAPERS_DB_GZ)
    if arxiv_pipe is not None:
        state.pipelines["arxiv"] = arxiv_pipe
    fin_pipe = _load_pipeline("finance", cfg.FINANCE_DB, cfg.FINANCE_INDEX)
    if fin_pipe is not None:
        state.pipelines["finance"] = fin_pipe
    state.loaded_at = round(time.perf_counter() - t0, 2)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    cfg.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    init_pipelines()
    yield


app = FastAPI(
    title="PaperMind Hybrid RAG API",
    version="2.0.0",
    description=(
        "Production hybrid retrieval service over 30,000 ArXiv AI/ML papers and "
        "messy financial PDFs (tables & chart captions). Combines SQLite FTS5 BM25, "
        "quantized FAISS dense search, RRF fusion, cross-encoder reranking, and CRAG gating."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_pipe(collection: str) -> RagPipeline:
    pipe = state.pipelines.get(collection)
    if pipe is None:
        raise HTTPException(
            status_code=503,
            detail=f"Collection '{collection}' index is not loaded. Run ingestion first.",
        )
    return pipe


def _format_source(doc: dict, score: float, rank: int) -> dict:
    return {
        "rank": rank,
        "id": doc["arxiv_id"],
        "title": doc["title"],
        "snippet": doc.get("abstract", doc.get("text", "")),
        "authors": doc.get("authors", []),
        "published": doc.get("published", ""),
        "year": doc.get("year", 0),
        "primary_category": doc.get("primary_category", ""),
        "categories": doc.get("categories", []),
        "url": doc.get("pdf_url", ""),
        "score": round(float(score), 4),
    }


def _safe_read_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "collections": {
            name: pipe.retriever.num_docs()
            for name, pipe in state.pipelines.items()
        },
        "llm_mode": state.llm.mode if state.llm else "uninitialized",
        "cold_load_s": state.loaded_at,
    }


@app.get("/api/stats")
def stats() -> dict:
    out: dict = {
        "llm_mode": state.llm.mode if state.llm else "none",
        "embed_model": cfg.EMBED_MODEL,
        "rerank_model": cfg.RERANK_MODEL,
        "collections": {},
    }
    for name, pipe in state.pipelines.items():
        manifest_path = cfg.MANIFEST_JSON if name == "arxiv" else cfg.FINANCE_MANIFEST
        out["collections"][name] = {
            "count": pipe.retriever.num_docs(),
            "years": list(pipe.retriever.year_range()),
            "categories": pipe.retriever.category_counts(),
            "manifest": _safe_read_json(manifest_path),
        }
    return out


@app.get("/api/results")
def results() -> dict:
    return {
        "arxiv": _safe_read_json(cfg.RESULTS_JSON),
        "finance": _safe_read_json(cfg.FINANCE_RESULTS_JSON),
        "index_benchmark": _safe_read_json(cfg.EVAL_DIR / "index_benchmark.json"),
    }


@app.post("/api/query")
def query_rag(req: QueryRequest) -> dict:
    pipe = _get_pipe(req.collection)
    effective_mode = req.mode if req.rerank or req.mode != "hybrid_rerank" else "hybrid"
    effective_rerank = effective_mode == "hybrid_rerank"

    # Finance PDFs can use slightly more lenient threshold unless calibrated; use config defaults for arxiv.
    rel_thr = cfg.RELEVANCE_THRESHOLD if req.collection == "arxiv" else min(cfg.RELEVANCE_THRESHOLD, -2.5)
    low_thr = cfg.AMBIGUOUS_LOW if req.collection == "arxiv" else min(cfg.AMBIGUOUS_LOW, -4.0)
    high_thr = cfg.AMBIGUOUS_HIGH if req.collection == "arxiv" else 0.5

    t0 = time.perf_counter()
    chunks, scores, q_used, rewritten, refused, decision, trace = pipe.decide(
        req.question,
        history=req.history,
        top_k=req.top_k,
        rerank=effective_rerank,
        mode=effective_mode,
        categories=req.categories,
        year_min=req.year_min,
        year_max=req.year_max,
        low_threshold=low_thr,
        high_threshold=high_thr,
        rel_threshold=rel_thr,
        allow_retry=(req.collection == "arxiv"),
    )
    t_gen = time.perf_counter()
    if refused:
        answer = REFUSAL if req.collection == "arxiv" else (
            "No strong match found in the indexed financial documents. "
            "Try a more specific metric, issuer, year, or table/figure label."
        )
        citations = {"cited": [], "valid_cited": [], "invalid_cited": [], "has_citation": False, "citation_precision": 0.0}
    else:
        answer = pipe.llm.generate(req.question, chunks)
        citations = validate_citations(answer, chunks)
    gen_ms = round((time.perf_counter() - t_gen) * 1000, 2)
    total_ms = round((time.perf_counter() - t0) * 1000, 2)
    trace_dict = trace.as_dict()
    trace_dict["generate_ms"] = gen_ms
    trace_dict["pipeline_total_ms"] = total_ms

    return {
        "answer": answer,
        "refused": refused,
        "decision": decision,
        "query_used": q_used,
        "original_query": req.question,
        "rewritten": rewritten,
        "collection": req.collection,
        "mode": effective_mode,
        "citations": citations,
        "sources": [_format_source(c, s, i + 1) for i, (c, s) in enumerate(zip(chunks, scores))],
        "trace": trace_dict,
    }


@app.post("/api/query/compare")
def compare_rerank(req: CompareRequest) -> dict:
    """Run the same query with Hybrid RRF (before rerank) vs Hybrid + Cross-Encoder (after)."""
    pipe = _get_pipe(req.collection)
    before_chunks, before_scores, before_trace = pipe.retriever.retrieve_full(
        req.question,
        top_k=req.top_k,
        rerank=False,
        mode="hybrid",
        categories=req.categories,
        year_min=req.year_min,
        year_max=req.year_max,
    )
    after_chunks, after_scores, after_trace = pipe.retriever.retrieve_full(
        req.question,
        top_k=req.top_k,
        rerank=True,
        mode="hybrid_rerank",
        categories=req.categories,
        year_min=req.year_min,
        year_max=req.year_max,
    )
    before_ranks = {c["arxiv_id"]: i + 1 for i, c in enumerate(before_chunks)}
    after_items = []
    for i, (c, s) in enumerate(zip(after_chunks, after_scores)):
        item = _format_source(c, s, i + 1)
        prev = before_ranks.get(c["arxiv_id"])
        item["prev_rank"] = prev
        item["rank_delta"] = (prev - (i + 1)) if prev is not None else None
        after_items.append(item)

    return {
        "question": req.question,
        "collection": req.collection,
        "before": {
            "mode": "hybrid",
            "sources": [_format_source(c, s, i + 1) for i, (c, s) in enumerate(zip(before_chunks, before_scores))],
            "trace": before_trace.as_dict(),
        },
        "after": {
            "mode": "hybrid_rerank",
            "sources": after_items,
            "trace": after_trace.as_dict(),
        },
    }


@app.post("/api/query/stream")
def query_stream(req: QueryRequest):
    """SSE endpoint emitting metadata, answer tokens, and completion trace."""
    pipe = _get_pipe(req.collection)
    effective_mode = req.mode if req.rerank or req.mode != "hybrid_rerank" else "hybrid"
    chunks, scores, q_used, rewritten, refused, decision, trace = pipe.decide(
        req.question,
        history=req.history,
        top_k=req.top_k,
        rerank=(effective_mode == "hybrid_rerank"),
        mode=effective_mode,
        categories=req.categories,
        year_min=req.year_min,
        year_max=req.year_max,
        allow_retry=(req.collection == "arxiv"),
    )
    sources = [_format_source(c, s, i + 1) for i, (c, s) in enumerate(zip(chunks, scores))]

    def event_gen():
        meta = {
            "type": "meta",
            "refused": refused,
            "decision": decision,
            "query_used": q_used,
            "rewritten": rewritten,
            "sources": sources,
            "trace": trace.as_dict(),
        }
        yield f"data: {json.dumps(meta)}\n\n"
        if refused:
            yield f"data: {json.dumps({'type': 'token', 'text': REFUSAL})}\n\n"
        else:
            for tok in pipe.llm.stream(req.question, chunks):
                yield f"data: {json.dumps({'type': 'token', 'text': tok})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


def _append_to_finance_index(new_chunks: list[dict], doc_stats: dict) -> None:
    """Append newly parsed PDF chunks to finance.db + finance.index atomically under lock."""
    with _INDEX_LOCK:
        # Read existing rows from finance.db if present.
        existing_rows: list[dict] = []
        if cfg.FINANCE_DB.exists():
            conn = sqlite3.connect(str(cfg.FINANCE_DB))
            rows = conn.execute(
                "SELECT arxiv_id, title, abstract, authors, published, year, primary_category, categories, pdf_url "
                "FROM papers ORDER BY id"
            ).fetchall()
            conn.close()
            for r in rows:
                existing_rows.append({
                    "arxiv_id": r[0],
                    "title": r[1],
                    "abstract": r[2],
                    "authors": json.loads(r[3]) if r[3] else [],
                    "published": r[4],
                    "year": r[5],
                    "primary_category": r[6],
                    "categories": r[7].split() if r[7] else [],
                    "pdf_url": r[8],
                })

        # Deduplicate by chunk id in case the same file is re-uploaded.
        new_ids = {c["arxiv_id"] for c in new_chunks}
        prefix = new_chunks[0]["arxiv_id"].split("__")[0] + "__"
        kept_idx = [i for i, r in enumerate(existing_rows) if not r["arxiv_id"].startswith(prefix) and r["arxiv_id"] not in new_ids]
        combined = [existing_rows[i] for i in kept_idx] + new_chunks

        # Reuse embeddings for unchanged chunks when index matches, else re-embed all.
        enc = state.shared_embedder
        if enc is None:
            raise RuntimeError("Embedder is not initialized.")

        new_texts = [f"Title: {c['title']}\nAbstract: {c['abstract']}" for c in new_chunks]
        new_emb = np.ascontiguousarray(
            enc.encode(new_texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True),
            dtype="float32",
        )

        if cfg.FINANCE_INDEX.exists() and len(kept_idx) > 0:
            old_idx = faiss.read_index(str(cfg.FINANCE_INDEX))
            if old_idx.ntotal == len(existing_rows):
                old_vecs = np.vstack([old_idx.reconstruct(i) for i in kept_idx]).astype("float32")
                all_vecs = np.vstack([old_vecs, new_emb])
            else:
                all_texts = [f"Title: {c['title']}\nAbstract: {c['abstract']}" for c in combined]
                all_vecs = np.ascontiguousarray(
                    enc.encode(all_texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True),
                    dtype="float32",
                )
        else:
            all_vecs = new_emb

        # Close old read-only handle before replacing DB file.
        old_pipe = state.pipelines.pop("finance", None)
        if old_pipe is not None:
            old_pipe.retriever.store.close()

        create_database(cfg.FINANCE_DB, combined)
        idx = faiss.IndexFlatIP(all_vecs.shape[1])
        idx.add(all_vecs)
        faiss.write_index(idx, str(cfg.FINANCE_INDEX))

        # Update finance manifest.
        manifest = _safe_read_json(cfg.FINANCE_MANIFEST) or {"documents": []}
        docs = [d for d in manifest.get("documents", []) if d.get("file") != doc_stats["file"]]
        docs.append(doc_stats)
        manifest.update({
            "corpus_size": len(combined),
            "documents": docs,
            "chunk_types": {
                "table": sum(1 for c in combined if c["primary_category"] == "table"),
                "figure": sum(1 for c in combined if c["primary_category"] == "figure"),
                "prose": sum(1 for c in combined if c["primary_category"] == "prose"),
            },
            "faiss_bytes": cfg.FINANCE_INDEX.stat().st_size,
            "db_bytes": cfg.FINANCE_DB.stat().st_size,
        })
        cfg.FINANCE_MANIFEST.write_text(json.dumps(manifest, indent=2))

        fin_pipe = _load_pipeline("finance", cfg.FINANCE_DB, cfg.FINANCE_INDEX)
        if fin_pipe is not None:
            state.pipelines["finance"] = fin_pipe


@app.post("/api/ingest/pdf")
async def ingest_uploaded_pdf(file: UploadFile = File(...)) -> dict:
    """Parse an uploaded messy PDF (tables + chart captions + prose) and index it live."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="PDF exceeds 25 MB limit.")
    if not data.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid PDF.")

    safe_name = _SAFE_NAME_RE.sub("_", Path(file.filename).name)
    if not safe_name.lower().endswith(".pdf"):
        safe_name += ".pdf"
    cfg.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    dest = cfg.UPLOADS_DIR / safe_name
    dest.write_bytes(data)

    t0 = time.perf_counter()
    chunks, doc_stats = parse_pdf(dest, max_pages=120)
    if not chunks:
        raise HTTPException(status_code=422, detail="Could not extract readable text or tables from this PDF.")
    _append_to_finance_index(chunks, doc_stats)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "status": "indexed",
        "stats": doc_stats,
        "elapsed_ms": elapsed_ms,
        "preview": [
            {
                "id": c["arxiv_id"],
                "type": c["primary_category"],
                "title": c["title"],
                "snippet": c["abstract"][:420],
            }
            for c in (
                [x for x in chunks if x["primary_category"] == "table"][:2]
                + [x for x in chunks if x["primary_category"] == "figure"][:1]
                + [x for x in chunks if x["primary_category"] == "prose"][:1]
            )
        ],
    }


@app.get("/uploads/{filename}")
def serve_upload(filename: str):
    safe = _SAFE_NAME_RE.sub("_", Path(filename).name)
    path = cfg.UPLOADS_DIR / safe
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(str(path), media_type="application/pdf")


if cfg.FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(cfg.FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index():
    index_html = cfg.FRONTEND_DIR / "index.html"
    if index_html.exists():
        return FileResponse(str(index_html))
    return {"message": "PaperMind API is running. Visit /docs for OpenAPI documentation."}

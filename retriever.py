"""Hybrid retrieval: SQLite FTS5 BM25 + FAISS dense + RRF + cross-encoder rerank."""
from __future__ import annotations

import collections
import re
import time
from dataclasses import dataclass, field
from typing import Iterable

import faiss
faiss.omp_set_num_threads(1)
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

import config as cfg
from db import PaperStore

_TOKEN_RE = re.compile(r"\w+")
_EMPTY_PIPE_RE = re.compile(r"(?:\|\s*){2,}")
_MD_SEP_RE = re.compile(r"^\|[\s\-:|]+\|\s*$", re.MULTILINE)


def compact_for_reranker(text: str) -> str:
    """Strip Markdown table padding pipes and separator rules so 512 tokens hold real content."""
    s = _MD_SEP_RE.sub("", text)
    s = _EMPTY_PIPE_RE.sub(" | ", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


@dataclass
class RetrievalTrace:
    mode: str = "hybrid_rerank"
    embed_ms: float = 0.0
    dense_ms: float = 0.0
    sparse_ms: float = 0.0
    rrf_ms: float = 0.0
    fetch_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0
    dense_hits: int = 0
    sparse_hits: int = 0
    fused_candidates: int = 0
    cache_hit: bool = False
    filtered: bool = False
    filters: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "embed_ms": round(self.embed_ms, 2),
            "dense_ms": round(self.dense_ms, 2),
            "sparse_ms": round(self.sparse_ms, 2),
            "rrf_ms": round(self.rrf_ms, 2),
            "fetch_ms": round(self.fetch_ms, 2),
            "rerank_ms": round(self.rerank_ms, 2),
            "total_ms": round(self.total_ms, 2),
            "dense_hits": self.dense_hits,
            "sparse_hits": self.sparse_hits,
            "fused_candidates": self.fused_candidates,
            "cache_hit": self.cache_hit,
            "filtered": self.filtered,
            "filters": self.filters,
        }


def rrf_fuse(
    results_list: list[list[tuple[int, float]]],
    weights: list[float] | None = None,
    k: int = 60,
) -> list[tuple[int, float]]:
    """Weighted Reciprocal Rank Fusion over ranked (doc_id, score) lists."""
    if weights is None:
        weights = [1.0] * len(results_list)
    agg: dict[int, float] = {}
    for res, w in zip(results_list, weights):
        if w <= 0.0:
            continue
        for rank, (doc_id, _) in enumerate(res):
            agg[doc_id] = agg.get(doc_id, 0.0) + w / (k + rank + 1)
    return sorted(agg.items(), key=lambda x: x[1], reverse=True)


class Retriever:
    def __init__(
        self,
        db_path=None,
        gz_path=None,
        index_path=None,
        embed_model: str | None = None,
        rerank_model: str | None = None,
        lazy_reranker: bool = True,
        load_embedder: bool = True,
    ) -> None:
        self.store = PaperStore(db_path or cfg.PAPERS_DB, gz_path or cfg.PAPERS_DB_GZ)
        self.index = faiss.read_index(str(index_path or cfg.FAISS_INDEX))
        self._configure_index_params(self.index)

        self.embed_model_name = embed_model or cfg.EMBED_MODEL
        self.query_prefix = (
            "Represent this sentence for searching relevant passages: "
            if "bge-" in self.embed_model_name.lower()
            else ""
        )
        self.rerank_model_name = rerank_model or cfg.RERANK_MODEL

        self.embedder: SentenceTransformer | None = (
            SentenceTransformer(self.embed_model_name, device=cfg.INFER_DEVICE)
            if load_embedder
            else None
        )
        self.reranker: CrossEncoder | None = (
            None
            if lazy_reranker
            else CrossEncoder(
                self.rerank_model_name,
                max_length=cfg.RERANK_MAX_LENGTH,
                device=cfg.INFER_DEVICE,
            )
        )
        self._query_cache: collections.OrderedDict[str, np.ndarray] = collections.OrderedDict()
        self._cache_size = cfg.QUERY_CACHE_SIZE

    @staticmethod
    def _configure_index_params(index: faiss.Index) -> None:
        if hasattr(index, "nprobe"):
            index.nprobe = cfg.FAISS_NPROBE
        if hasattr(index, "hnsw"):
            index.hnsw.efSearch = cfg.FAISS_EF_SEARCH

    def _ensure_embedder(self) -> SentenceTransformer:
        if self.embedder is None:
            self.embedder = SentenceTransformer(self.embed_model_name, device=cfg.INFER_DEVICE)
        return self.embedder

    def _ensure_reranker(self) -> CrossEncoder:
        if self.reranker is None:
            self.reranker = CrossEncoder(
                self.rerank_model_name,
                max_length=cfg.RERANK_MAX_LENGTH,
                device=cfg.INFER_DEVICE,
            )
        return self.reranker

    def num_docs(self) -> int:
        return self.store.count()

    def year_range(self) -> tuple[int, int]:
        return self.store.year_range()

    def category_counts(self) -> dict[str, int]:
        return self.store.category_counts()

    def encode_query(self, query: str) -> tuple[np.ndarray, bool]:
        key = query.strip()
        cached = self._query_cache.get(key)
        if cached is not None:
            self._query_cache.move_to_end(key)
            return cached, True
        text = f"{self.query_prefix}{key}" if self.query_prefix else key
        vec = self._ensure_embedder().encode([text], normalize_embeddings=True, convert_to_numpy=True)
        vec = np.ascontiguousarray(vec, dtype="float32")
        if self._cache_size > 0:
            self._query_cache[key] = vec
            if len(self._query_cache) > self._cache_size:
                self._query_cache.popitem(last=False)
        return vec, False

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        vecs = self._ensure_embedder().encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.ascontiguousarray(vecs, dtype="float32")

    def _dense_search(
        self,
        q_vec: np.ndarray,
        k: int,
        allowed_ids: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        k = min(int(k), self.index.ntotal)
        if k <= 0:
            return []
        if allowed_ids is None:
            scores, ids = self.index.search(q_vec, k)
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

        if not allowed_ids:
            return []
        # Exact subset filtering via IDSelectorArray when supported, otherwise oversample+filter.
        id_arr = np.fromiter(sorted(allowed_ids), dtype=np.int64)
        try:
            sel = faiss.IDSelectorArray(len(id_arr), faiss.swig_ptr(id_arr))
            params = faiss.SearchParameters(sel=sel)
            if hasattr(self.index, "nprobe"):
                params = faiss.SearchParametersIVF(sel=sel, nprobe=self.index.nprobe)
            elif hasattr(self.index, "hnsw"):
                params = faiss.SearchParametersHNSW(sel=sel, efSearch=max(self.index.hnsw.efSearch, k))
            scores, ids = self.index.search(q_vec, min(k, len(id_arr)), params=params)
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
        except Exception:
            over_k = min(self.index.ntotal, max(k * 10, 400))
            scores, ids = self.index.search(q_vec, over_k)
            out: list[tuple[int, float]] = []
            for i, s in zip(ids[0], scores[0]):
                if i >= 0 and int(i) in allowed_ids:
                    out.append((int(i), float(s)))
                    if len(out) >= k:
                        break
            return out

    def _sparse_search(
        self,
        query: str,
        k: int,
        categories: Iterable[str] | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
    ) -> list[tuple[int, float]]:
        return self.store.bm25_search(
            query=query,
            top_k=k,
            categories=categories,
            year_min=year_min,
            year_max=year_max,
        )

    def retrieve_full(
        self,
        query: str,
        top_k: int = cfg.FUSED_TOP_K,
        rerank: bool = True,
        rerank_top_n: int = cfg.RERANK_TOP_N,
        mode: str | None = None,
        categories: Iterable[str] | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        rrf_k: int = cfg.RRF_K,
        dense_weight: float = cfg.RRF_DENSE_WEIGHT,
        sparse_weight: float = cfg.RRF_SPARSE_WEIGHT,
    ) -> tuple[list[dict], list[float], RetrievalTrace]:
        """Run retrieval and return (chunks, scores, trace)."""
        t_all = time.perf_counter()
        if mode is None:
            mode = "hybrid_rerank" if rerank else "hybrid"

        cat_list = [c for c in (categories or []) if c]
        filtered = self.store.has_filters(cat_list, year_min, year_max)
        trace = RetrievalTrace(
            mode=mode,
            filtered=filtered,
            filters={"categories": cat_list, "year_min": year_min, "year_max": year_max},
        )

        allowed_ids: set[int] | None = None
        if filtered and mode in ("dense", "hybrid", "hybrid_rerank"):
            allowed_ids = self.store.allowed_ids(cat_list, year_min, year_max)
            if not allowed_ids:
                trace.total_ms = (time.perf_counter() - t_all) * 1000
                return [], [], trace

        pool_k = max(int(top_k), int(rerank_top_n))
        dense_k = max(cfg.DENSE_TOP_K, pool_k)
        sparse_k = max(cfg.SPARSE_TOP_K, pool_k)

        dense_res: list[tuple[int, float]] = []
        sparse_res: list[tuple[int, float]] = []

        if mode in ("dense", "hybrid", "hybrid_rerank"):
            t0 = time.perf_counter()
            q_vec, cache_hit = self.encode_query(query)
            trace.embed_ms = (time.perf_counter() - t0) * 1000
            trace.cache_hit = cache_hit

            t0 = time.perf_counter()
            dense_res = self._dense_search(q_vec, dense_k, allowed_ids=allowed_ids)
            trace.dense_ms = (time.perf_counter() - t0) * 1000
            trace.dense_hits = len(dense_res)

        if mode in ("sparse", "hybrid", "hybrid_rerank"):
            t0 = time.perf_counter()
            sparse_res = self._sparse_search(
                query,
                sparse_k,
                categories=cat_list,
                year_min=year_min,
                year_max=year_max,
            )
            trace.sparse_ms = (time.perf_counter() - t0) * 1000
            trace.sparse_hits = len(sparse_res)

        t0 = time.perf_counter()
        if mode == "dense":
            ranked = dense_res[:pool_k]
        elif mode == "sparse":
            ranked = sparse_res[:pool_k]
        else:
            ranked = rrf_fuse(
                [dense_res, sparse_res],
                weights=[dense_weight, sparse_weight],
                k=rrf_k,
            )[:pool_k]
        trace.rrf_ms = (time.perf_counter() - t0) * 1000
        trace.fused_candidates = len(ranked)

        if not ranked:
            trace.total_ms = (time.perf_counter() - t_all) * 1000
            return [], [], trace

        t0 = time.perf_counter()
        doc_ids = [doc_id for doc_id, _ in ranked]
        doc_map = self.store.get_many(doc_ids)
        cands: list[dict] = []
        scores: list[float] = []
        for doc_id, s in ranked:
            doc = doc_map.get(doc_id)
            if doc is not None:
                cands.append(doc)
                scores.append(float(s))
        trace.fetch_ms = (time.perf_counter() - t0) * 1000

        if mode == "hybrid_rerank" and rerank and cands:
            t0 = time.perf_counter()
            reranker = self._ensure_reranker()
            pairs = [(query, compact_for_reranker(c["text"])) for c in cands]
            ce_raw = reranker.predict(
                pairs,
                batch_size=cfg.RERANK_BATCH_SIZE,
                show_progress_bar=False,
            )
            ce_scores = [float(x) for x in ce_raw]
            order = sorted(range(len(cands)), key=lambda i: ce_scores[i], reverse=True)
            cands = [cands[i] for i in order[:rerank_top_n]]
            scores = [ce_scores[i] for i in order[:rerank_top_n]]
            trace.rerank_ms = (time.perf_counter() - t0) * 1000
        else:
            cands = cands[:rerank_top_n]
            scores = scores[:rerank_top_n]

        trace.total_ms = (time.perf_counter() - t_all) * 1000
        return cands, scores, trace

    def retrieve(
        self,
        query: str,
        top_k: int = cfg.FUSED_TOP_K,
        rerank: bool = True,
        **kwargs,
    ) -> list[dict]:
        chunks, _, _ = self.retrieve_full(query, top_k=top_k, rerank=rerank, **kwargs)
        return chunks

    def retrieve_with_scores(
        self,
        query: str,
        top_k: int = cfg.FUSED_TOP_K,
        rerank: bool = True,
        **kwargs,
    ) -> tuple[list[dict], list[float]]:
        chunks, scores, _ = self.retrieve_full(query, top_k=top_k, rerank=rerank, **kwargs)
        return chunks, scores

    @staticmethod
    def tokenize_overlap(query: str, text: str) -> float:
        q_toks = {t for t in _TOKEN_RE.findall(query.lower()) if len(t) > 2}
        if not q_toks:
            return 0.0
        t_toks = set(_TOKEN_RE.findall(text.lower()))
        return len(q_toks & t_toks) / len(q_toks)


if __name__ == "__main__":
    r = Retriever()
    q = "How does LoRA reduce memory during LLM fine-tuning?"
    chunks, scores, tr = r.retrieve_full(q)
    print("Trace:", tr.as_dict())
    for c, s in zip(chunks, scores):
        print(f"{s:+.3f}  [{c['arxiv_id']}] ({c['primary_category']}, {c['year']}) {c['title'][:65]}")

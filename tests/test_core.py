"""Unit and integration tests for PaperMind core modules and FastAPI backend."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import faiss
import numpy as np
import pytest

from db import PaperStore, build_fts_query, create_database, extract_query_terms
from eval import hit_at_k, mrr_at_k, ndcg_at_k, precision_at_k, recall_at_k
from llm import extract_citations, split_sentences, validate_citations
from pdf_ingest import _collapse_empty_columns, _rows_to_markdown, clean_cell
from rag import carry_context_query, heuristic_rewrite
from retriever import rrf_fuse


def test_fts_query_quotes_hyphens_and_drops_stopwords():
    q = "How does GPT-4 use few-shot prompting in the paper?"
    terms = extract_query_terms(q)
    assert "gpt-4" in terms
    assert "few-shot" in terms
    assert "how" not in terms
    assert "paper" not in terms
    fts = build_fts_query(q)
    assert '"gpt-4"' in fts
    assert '"few-shot"' in fts
    assert " OR " in fts


def test_fts_query_fallback_when_all_stopwords():
    fts = build_fts_query("what is the")
    assert '"what"' in fts


def test_sqlite_fts5_roundtrip_and_filters(tmp_path: Path):
    papers = [
        {
            "arxiv_id": "2401.00001",
            "title": "LoRA Adapter Tuning for Language Models",
            "abstract": "Low-rank adaptation reduces GPU memory footprint during LLM fine-tuning.",
            "authors": ["Alice Smith"],
            "published": "2024-01-10",
            "year": 2024,
            "primary_category": "cs.CL",
            "categories": ["cs.CL", "cs.LG"],
            "pdf_url": "https://arxiv.org/pdf/2401.00001",
        },
        {
            "arxiv_id": "2305.00002",
            "title": "Diffusion Models for Image Synthesis",
            "abstract": "Denoising diffusion probabilistic models generate sharp images with fewer steps.",
            "authors": ["Bob Jones"],
            "published": "2023-05-03",
            "year": 2023,
            "primary_category": "cs.CV",
            "categories": ["cs.CV"],
            "pdf_url": "https://arxiv.org/pdf/2305.00002",
        },
    ]
    db_path = tmp_path / "test.db"
    create_database(db_path, papers)
    store = PaperStore(db_path)
    try:
        assert store.count() == 2
        assert store.year_range() == (2023, 2024)
        hits = store.bm25_search("LoRA memory fine-tuning", top_k=5)
        assert hits and hits[0][0] == 0
        filtered = store.bm25_search("models", top_k=5, categories=["cs.CV"], year_max=2023)
        assert [doc_id for doc_id, _ in filtered] == [1]
    finally:
        store.close()


def test_rrf_fusion_promotes_consensus_document():
    dense = [(10, 0.9), (20, 0.8), (30, 0.7)]
    sparse = [(20, 12.0), (40, 10.0), (10, 8.0)]
    fused = rrf_fuse([dense, sparse], weights=[1.0, 1.0], k=60)
    top_ids = [doc_id for doc_id, _ in fused[:2]]
    assert set(top_ids) == {10, 20}


def test_pdf_table_cleaning_and_markdown():
    assert clean_cell("96 ,169") == "96,169"
    assert clean_cell("$  130,497") == "$130,497"
    rows = [
        ["Revenue", "$", "130,497", "", "$", "60,922"],
        ["Gross profit", "97,858", "", "", "44,301", ""],
    ]
    collapsed = _collapse_empty_columns(rows)
    assert collapsed[0] == ["Revenue", "$130,497", "$60,922"]
    assert collapsed[1] == ["Gross profit", "97,858", "44,301"]
    md = _rows_to_markdown(collapsed)
    assert "| Revenue | $130,497 | $60,922 |" in md
    assert "| --- | --- | --- |" in md


def test_citations_and_sentence_splitting():
    sents = split_sentences(
        "We evaluate e.g. ResNet-50 on ImageNet at 94.2% accuracy. "
        "Latency dropped by 38% across all batch sizes."
    )
    assert len(sents) == 2
    assert "e.g. ResNet-50" in sents[0]
    assert "94.2%" in sents[0]

    chunks = [{"arxiv_id": "2401.12345"}, {"arxiv_id": "2402.54321"}]
    ans = "Claim A [2401.12345]. Claim B [9999.00000]."
    assert extract_citations(ans) == ["2401.12345", "9999.00000"]
    v = validate_citations(ans, chunks)
    assert v["has_citation"] is True
    assert v["citation_precision"] == 0.5
    assert v["invalid_cited"] == ["9999.00000"]


def test_ir_metrics_math():
    ranked = ["a", "b", "c", "d", "e"]
    gold = {"c"}
    assert hit_at_k(ranked, gold, 1) == 0.0
    assert hit_at_k(ranked, gold, 3) == 1.0
    assert recall_at_k(ranked, gold, 5) == 1.0
    assert mrr_at_k(ranked, gold, 10) == pytest.approx(1.0 / 3.0)
    assert ndcg_at_k(ranked, gold, 10) == pytest.approx(1.0 / np.log2(4))
    assert precision_at_k(ranked, gold, 5) == pytest.approx(0.2)


def test_heuristic_rewrite_strips_leadins():
    assert heuristic_rewrite("How does LoRA reduce GPU memory during training?") == "LoRA reduce GPU memory during training"


def test_carry_context_ignores_relative_that_but_expands_followups():
    hist = [{"role": "user", "content": "How does LoRA reduce GPU memory usage during fine-tuning?"}]
    standalone = "Compare retrieval-augmented generation methods that reduce hallucinations."
    assert carry_context_query(standalone, hist) == standalone
    assert "LoRA" in carry_context_query("How does it work on multi-GPU setups?", hist)
    assert "LoRA" in carry_context_query("What about memory overhead for this method?", hist)
    assert "LoRA" in carry_context_query("Any limitations?", hist)


def test_fastapi_endpoints_with_mocked_pipeline(tmp_path: Path):
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    import api.main as api_main
    from llm import LLM
    from rag import RagPipeline

    papers = [
        {
            "arxiv_id": "nvidia_fy25_10k__p52_t0_0",
            "title": "NVIDIA FY2025 10-K — Income Statement (p.52)",
            "abstract": "[Table | Page 52]\n| Metric | FY2025 | FY2024 |\n| --- | --- | --- |\n| Revenue | $130,497 | $60,922 |",
            "authors": ["NVIDIA Corporation"],
            "published": "2025-02-26",
            "year": 2025,
            "primary_category": "table",
            "categories": ["table", "fin.10k"],
            "pdf_url": "https://example.com/nvda.pdf#page=52",
        },
        {
            "arxiv_id": "fed_mpr_2025__p15_s0",
            "title": "Federal Reserve MPR (p.15)",
            "abstract": "The 12-month change in PCE inflation was 2.1 percent in April 2025.",
            "authors": ["Federal Reserve Board"],
            "published": "2025-06-20",
            "year": 2025,
            "primary_category": "prose",
            "categories": ["prose", "fin.macro"],
            "pdf_url": "https://example.com/fed.pdf#page=15",
        },
    ]
    db_path = tmp_path / "fin.db"
    create_database(db_path, papers)
    idx = faiss.IndexFlatIP(4)
    vecs = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype="float32")
    idx.add(vecs)
    idx_path = tmp_path / "fin.index"
    faiss.write_index(idx, str(idx_path))

    class DummyRetriever:
        def __init__(self):
            self.store = PaperStore(db_path)
            self.embedder = None
            self.reranker = None

        def encode_texts(self, texts):
            out = []
            for t in texts:
                if "revenue" in t.lower() or "130,497" in t.lower():
                    out.append([1.0, 0.0, 0.0, 0.0])
                else:
                    out.append([0.0, 1.0, 0.0, 0.0])
            return np.asarray(out, dtype="float32")

        def num_docs(self):
            return self.store.count()

        def year_range(self):
            return self.store.year_range()

        def category_counts(self):
            return self.store.category_counts()

        def retrieve_full(self, query, **kwargs):
            from retriever import RetrievalTrace
            doc_map = self.store.get_many([0, 1])
            docs = [doc_map[0], doc_map[1]] if "revenue" in query.lower() else [doc_map[1], doc_map[0]]
            scores = [2.5, -1.0] if kwargs.get("rerank") else [0.032, 0.016]
            return docs, scores, RetrievalTrace(mode=kwargs.get("mode") or "hybrid_rerank", total_ms=4.2)

    orig_pipelines = dict(api_main.state.pipelines)
    orig_llm = api_main.state.llm
    try:
        dummy_ret = DummyRetriever()
        dummy_llm = LLM(encode_fn=dummy_ret.encode_texts)
        api_main.state.pipelines = {"finance": RagPipeline(dummy_ret, dummy_llm)}
        api_main.state.llm = dummy_llm
        client = TestClient(api_main.app)

        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["collections"]["finance"] == 2

        q = client.post("/api/query", json={"question": "What was NVIDIA revenue in FY2025?", "collection": "finance"})
        assert q.status_code == 200
        body = q.json()
        assert body["refused"] is False
        assert "130,497" in body["sources"][0]["snippet"]

        cmp = client.post("/api/query/compare", json={"question": "What was NVIDIA revenue?", "collection": "finance"})
        assert cmp.status_code == 200
        assert "before" in cmp.json() and "after" in cmp.json()

        bad = client.post("/api/ingest/pdf", files={"file": ("note.txt", b"hello", "text/plain")})
        assert bad.status_code == 400
    finally:
        api_main.state.pipelines = orig_pipelines
        api_main.state.llm = orig_llm

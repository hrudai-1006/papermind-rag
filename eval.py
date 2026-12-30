"""Comprehensive evaluation suite for PaperMind (30k ArXiv corpus).

Runs:
1. Validation-split hyperparameter tuning (RRF k/weights + CRAG logit thresholds).
2. Retrieval ablation on untouched test split (legacy rank_bm25, SQLite FTS5,
   legacy MiniLM-L6 dense, BGE-small dense, Hybrid RRF Flat/SQ8, Hybrid RRF + Rerank).
3. Latency breakdown (cold start, cached vs uncached p50/p95/p99, stage times) & RSS.
4. CRAG refusal evaluation (Easy OOD + Hard AI-adjacent OOD, Confusion Matrix, F1, AUROC).
5. Answer quality: citation hit rate, citation precision, and NLI faithfulness.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import sys
import time
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.metrics import roc_auc_score

import config as cfg
from db import PaperStore
from llm import LLM, extract_citations, split_sentences, validate_citations
from rag import RagPipeline
from retriever import Retriever, rrf_fuse

_TOK_RE = re.compile(r"\w+")
_CITE_STRIP_RE = re.compile(r"\s*\[\d{4}\.\d{4,5}(?:v\d+)?\]")


def load_json(p: Path):
    return json.loads(p.read_text())


def hit_at_k(ids: list[str], gold: set[str], k: int) -> float:
    return 1.0 if (set(ids[:k]) & gold) else 0.0


def recall_at_k(ids: list[str], gold: set[str], k: int) -> float:
    return len(set(ids[:k]) & gold) / max(len(gold), 1)


def mrr_at_k(ids: list[str], gold: set[str], k: int = 10) -> float:
    for i, rid in enumerate(ids[:k]):
        if rid in gold:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(ids: list[str], gold: set[str], k: int = 10) -> float:
    dcg = 0.0
    for i, rid in enumerate(ids[:k]):
        if rid in gold:
            dcg += 1.0 / np.log2(i + 2)
    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return (dcg / idcg) if idcg > 0 else 0.0


def precision_at_k(ids: list[str], gold: set[str], k: int = 5) -> float:
    return sum(1 for r in ids[:k] if r in gold) / max(k, 1)


def score_ranking(ranked_ids: list[str], gold_list: list[str]) -> dict[str, float]:
    gold = set(gold_list)
    return {
        "hit@1": hit_at_k(ranked_ids, gold, 1),
        "hit@3": hit_at_k(ranked_ids, gold, 3),
        "hit@5": hit_at_k(ranked_ids, gold, 5),
        "recall@10": recall_at_k(ranked_ids, gold, 10),
        "recall@20": recall_at_k(ranked_ids, gold, 20),
        "mrr@10": mrr_at_k(ranked_ids, gold, 10),
        "ndcg@10": ndcg_at_k(ranked_ids, gold, 10),
        "p@5": precision_at_k(ranked_ids, gold, 5),
    }


def summarize_metrics(rows: list[dict[str, float]], lats_ms: list[float]) -> dict:
    keys = rows[0].keys()
    out = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}
    arr = np.asarray(lats_ms, dtype="float64")
    out["p50_ms"] = round(float(np.percentile(arr, 50)), 1)
    out["p95_ms"] = round(float(np.percentile(arr, 95)), 1)
    out["p99_ms"] = round(float(np.percentile(arr, 99)), 1)
    out["mean_ms"] = round(float(np.mean(arr)), 1)
    out["n"] = len(rows)
    return out


def eval_legacy_rank_bm25(store: PaperStore, test_data: list[dict]) -> dict:
    """Measure v1 baseline: in-memory Python rank_bm25.BM25Okapi over all 30k papers."""
    t0 = time.perf_counter()
    arxiv_ids: list[str] = []
    corpus_toks: list[list[str]] = []
    for batch in store.iter_all_texts(batch_size=5000):
        for _, aid, title, abstract, _, _ in batch:
            arxiv_ids.append(aid)
            corpus_toks.append(_TOK_RE.findall(f"Title: {title}\nAbstract: {abstract}".lower()))
    bm25 = BM25Okapi(corpus_toks)
    build_s = time.perf_counter() - t0

    rows, lats = [], []
    # Warmup
    _ = bm25.get_scores(_TOK_RE.findall(test_data[0]["question"].lower()))
    for ex in test_data:
        t = time.perf_counter()
        sc = bm25.get_scores(_TOK_RE.findall(ex["question"].lower()))
        order = np.argsort(sc)[::-1][:20]
        lats.append((time.perf_counter() - t) * 1000)
        ids = [arxiv_ids[int(i)] for i in order]
        rows.append(score_ranking(ids, ex["gold_arxiv_ids"]))

    res = summarize_metrics(rows, lats)
    res["cold_build_s"] = round(build_s, 2)
    return res


def eval_dense_alt(store: PaperStore, emb_path: Path, model_name: str, test_data: list[dict]) -> dict:
    """Evaluate an alternative embedding matrix (e.g. legacy all-MiniLM-L6-v2) with FlatIP."""
    emb = np.load(emb_path).astype("float32")
    idx = faiss.IndexFlatIP(emb.shape[1])
    idx.add(emb)
    prefix = "Represent this sentence for searching relevant passages: " if "bge-" in model_name.lower() else ""
    enc = SentenceTransformer(model_name, device=cfg.INFER_DEVICE)

    id_rows = store.conn.execute("SELECT id, arxiv_id FROM papers ORDER BY id").fetchall()
    id_to_aid = {int(i): aid for i, aid in id_rows}

    # Warmup
    q0 = np.ascontiguousarray(enc.encode([prefix + test_data[0]["question"]], normalize_embeddings=True), dtype="float32")
    idx.search(q0, 20)

    rows, lats = [], []
    for ex in test_data:
        t = time.perf_counter()
        qv = np.ascontiguousarray(enc.encode([prefix + ex["question"]], normalize_embeddings=True), dtype="float32")
        _, nn = idx.search(qv, 20)
        lats.append((time.perf_counter() - t) * 1000)
        ids = [id_to_aid[int(i)] for i in nn[0] if i >= 0]
        rows.append(score_ranking(ids, ex["gold_arxiv_ids"]))
    return summarize_metrics(rows, lats)


def eval_retriever_mode(
    retriever: Retriever,
    data: list[dict],
    mode: str,
    pool_k: int = 24,
    rrf_k: int = 60,
    dense_w: float = 1.0,
    sparse_w: float = 1.0,
    use_cache: bool = False,
) -> tuple[dict, list[dict]]:
    if not use_cache:
        retriever._query_cache.clear()
    # Warmup
    retriever.retrieve_full(
        data[0]["question"],
        top_k=pool_k,
        rerank=(mode == "hybrid_rerank"),
        rerank_top_n=20,
        mode=mode,
        rrf_k=rrf_k,
        dense_weight=dense_w,
        sparse_weight=sparse_w,
    )
    if not use_cache:
        retriever._query_cache.clear()

    rows, lats, traces = [], [], []
    for ex in data:
        chunks, _, tr = retriever.retrieve_full(
            ex["question"],
            top_k=max(pool_k, 20),
            rerank=(mode == "hybrid_rerank"),
            rerank_top_n=20,
            mode=mode,
            rrf_k=rrf_k,
            dense_weight=dense_w,
            sparse_weight=sparse_w,
        )
        lats.append(tr.total_ms)
        traces.append(tr.as_dict())
        ids = [c["arxiv_id"] for c in chunks]
        rows.append(score_ranking(ids, ex["gold_arxiv_ids"]))

    summary = summarize_metrics(rows, lats)
    summary["stage_ms_mean"] = {
        k: round(float(np.mean([t[k] for t in traces])), 2)
        for k in ("embed_ms", "dense_ms", "sparse_ms", "rrf_ms", "fetch_ms", "rerank_ms")
    }
    return summary, traces


def tune_rrf_on_val(retriever: Retriever, val_data: list[dict]) -> dict:
    """Grid-search RRF k and (dense, sparse) weights on val split only (no test leakage)."""
    dense_lists = []
    sparse_lists = []
    id_rows = retriever.store.conn.execute("SELECT id, arxiv_id FROM papers ORDER BY id").fetchall()
    id_to_aid = {int(i): aid for i, aid in id_rows}
    for ex in val_data:
        qv, _ = retriever.encode_query(ex["question"])
        dense_lists.append(retriever._dense_search(qv, cfg.DENSE_TOP_K))
        sparse_lists.append(retriever._sparse_search(ex["question"], cfg.SPARSE_TOP_K))

    best = {"rrf_k": 60, "dense_weight": 1.0, "sparse_weight": 1.0, "mrr@10": -1.0, "recall@20": -1.0}
    grid = []
    for k in (20, 40, 60):
        for dw, sw in ((1.0, 1.0), (1.2, 0.8), (1.5, 0.7), (1.0, 0.6), (0.8, 1.2)):
            mrrs, recs = [], []
            for d_res, s_res, ex in zip(dense_lists, sparse_lists, val_data):
                fused = rrf_fuse([d_res, s_res], weights=[dw, sw], k=k)[:20]
                ids = [id_to_aid[i] for i, _ in fused]
                gold = set(ex["gold_arxiv_ids"])
                mrrs.append(mrr_at_k(ids, gold, 10))
                recs.append(recall_at_k(ids, gold, 20))
            m_mrr = float(np.mean(mrrs))
            m_rec = float(np.mean(recs))
            row = {"rrf_k": k, "dense_weight": dw, "sparse_weight": sw, "mrr@10": round(m_mrr, 4), "recall@20": round(m_rec, 4)}
            grid.append(row)
            if (m_mrr + 0.5 * m_rec) > (best["mrr@10"] + 0.5 * best["recall@20"]):
                best = row
    return {"best": best, "grid_size": len(grid)}


def calibrate_crag_on_val(
    retriever: Retriever,
    eval_val: list[dict],
    refusal_val: list[dict],
    rrf_k: int,
    dense_w: float,
    sparse_w: float,
) -> dict:
    """Choose optimal cross-encoder refusal logit threshold maximizing F1 on val split."""
    pos_scores: list[float] = []
    neg_scores: list[float] = []
    for ex in eval_val:
        _, sc, _ = retriever.retrieve_full(
            ex["question"], rerank=True, rrf_k=rrf_k, dense_weight=dense_w, sparse_weight=sparse_w
        )
        pos_scores.append(max(sc) if sc else -15.0)
    for ex in refusal_val:
        _, sc, _ = retriever.retrieve_full(
            ex["question"], rerank=True, rrf_k=rrf_k, dense_weight=dense_w, sparse_weight=sparse_w
        )
        neg_scores.append(max(sc) if sc else -15.0)

    best_thr = 0.0
    best_f1 = -1.0
    for thr in np.linspace(-6.0, 4.0, 101):
        tp = sum(1 for s in neg_scores if s < thr)
        fn = sum(1 for s in neg_scores if s >= thr)
        fp = sum(1 for s in pos_scores if s < thr)
        f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)

    y_true = [1] * len(neg_scores) + [0] * len(pos_scores)
    y_score = [-s for s in neg_scores] + [-s for s in pos_scores]
    return {
        "best_threshold": round(best_thr, 2),
        "val_refusal_f1": round(best_f1, 4),
        "val_auroc": round(float(roc_auc_score(y_true, y_score)), 4),
        "val_pos_median": round(float(np.median(pos_scores)), 3),
        "val_neg_median": round(float(np.median(neg_scores)), 3),
    }


def eval_refusal_test(
    pipe: RagPipeline,
    eval_test: list[dict],
    refusal_test: list[dict],
    threshold: float,
    rrf_k: int,
    dense_w: float,
    sparse_w: float,
    csv_out: Path | None = None,
) -> dict:
    """Evaluate CRAG refusal on untouched test split (easy + hard AI-adjacent OOD)."""
    import csv

    in_scores: list[float] = []
    easy_scores: list[float] = []
    hard_scores: list[float] = []
    refusal_rows: list[dict] = []

    for ex in eval_test:
        _, sc, _ = pipe.retriever.retrieve_full(
            ex["question"], rerank=True, rrf_k=rrf_k, dense_weight=dense_w, sparse_weight=sparse_w
        )
        in_scores.append(max(sc) if sc else -15.0)

    for ex in refusal_test:
        _, sc, _ = pipe.retriever.retrieve_full(
            ex["question"], rerank=True, rrf_k=rrf_k, dense_weight=dense_w, sparse_weight=sparse_w
        )
        ms = max(sc) if sc else -15.0
        refused = ms < threshold
        refusal_rows.append({
            "kind": ex["kind"],
            "question": ex["question"],
            "max_score": round(ms, 3),
            "got": "refuse" if refused else "answer",
            "status": "PASS" if refused else "FAIL",
        })
        if ex["kind"] == "easy_ood":
            easy_scores.append(ms)
        else:
            hard_scores.append(ms)

    if csv_out is not None:
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        with csv_out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["kind", "question", "max_score", "got", "status"])
            w.writeheader()
            w.writerows(refusal_rows)

    neg_scores = easy_scores + hard_scores
    tp = sum(1 for s in neg_scores if s < threshold)
    fn = sum(1 for s in neg_scores if s >= threshold)
    fp = sum(1 for s in in_scores if s < threshold)
    tn = sum(1 for s in in_scores if s >= threshold)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2 * prec * rec) / max(prec + rec, 1e-9)
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)

    y_true = [1] * len(neg_scores) + [0] * len(in_scores)
    y_score = [-s for s in neg_scores] + [-s for s in in_scores]

    easy_tp = sum(1 for s in easy_scores if s < threshold)
    hard_tp = sum(1 for s in hard_scores if s < threshold)

    return {
        "threshold": round(threshold, 2),
        "in_domain_n": len(in_scores),
        "out_domain_n": len(neg_scores),
        "confusion_matrix": {"tp_refused_ood": tp, "fn_answered_ood": fn, "fp_refused_indomain": fp, "tn_answered_indomain": tn},
        "refusal_precision": round(prec, 4),
        "refusal_recall": round(rec, 4),
        "refusal_f1": round(f1, 4),
        "accuracy": round(acc, 4),
        "auroc": round(float(roc_auc_score(y_true, y_score)), 4),
        "easy_ood_caught": f"{easy_tp}/{len(easy_scores)}",
        "easy_ood_rate": round(easy_tp / max(len(easy_scores), 1), 4),
        "hard_ai_ood_caught": f"{hard_tp}/{len(hard_scores)}",
        "hard_ai_ood_rate": round(hard_tp / max(len(hard_scores), 1), 4),
        "in_domain_false_refusal_rate": round(fp / max(len(in_scores), 1), 4),
        "auroc_easy_vs_in": round(float(roc_auc_score([1] * len(easy_scores) + [0] * len(in_scores), [-s for s in easy_scores] + [-s for s in in_scores])), 4),
        "auroc_hard_vs_in": round(float(roc_auc_score([1] * len(hard_scores) + [0] * len(in_scores), [-s for s in hard_scores] + [-s for s in in_scores])), 4),
    }


def eval_answers_and_nli(
    pipe: RagPipeline,
    test_data: list[dict],
    threshold: float,
    rrf_k: int = 60,
    dense_w: float = 1.0,
    sparse_w: float = 1.0,
    use_nli: bool = True,
    nli_model_name: str = "cross-encoder/nli-deberta-v3-small",
) -> dict:
    """Measure citation hit/validity rates and sentence-level NLI faithfulness."""
    nli = CrossEncoder(nli_model_name, device=cfg.INFER_DEVICE) if use_nli else None
    answered = 0
    refused = 0
    gold_cited = 0
    cite_prec_vals: list[float] = []
    entail_probs: list[float] = []
    contradict_probs: list[float] = []
    gen_lats: list[float] = []

    for ex in test_data:
        chunks, scores, _ = pipe.retriever.retrieve_full(
            ex["question"],
            rerank=True,
            rrf_k=rrf_k,
            dense_weight=dense_w,
            sparse_weight=sparse_w,
        )
        is_ref = (not chunks) or (max(scores) < threshold)
        if is_ref:
            refused += 1
            continue
        answered += 1
        t0 = time.perf_counter()
        ans = pipe.llm.generate(ex["question"], chunks)
        gen_lats.append((time.perf_counter() - t0) * 1000)
        cv = validate_citations(ans, chunks)
        cite_prec_vals.append(cv["citation_precision"])
        if any(g in cv["valid_cited"] for g in ex["gold_arxiv_ids"]):
            gold_cited += 1

        if nli is not None:
            chunk_by_id = {c["arxiv_id"]: c for c in chunks}
            for line in ans.splitlines():
                line = line.strip()
                if not line.startswith("- "):
                    continue
                body = line[2:].strip()
                cids = extract_citations(body)
                if not cids:
                    continue
                claim = _CITE_STRIP_RE.sub("", body).strip()
                premise_doc = chunk_by_id.get(cids[0])
                if not premise_doc or len(claim) < 15:
                    continue
                # DeBERTa-v3-small NLI is trained on short sentence premises, not full abstracts.
                prem_sents = split_sentences(premise_doc["abstract"]) or [premise_doc["abstract"][:400]]
                # Pick exact match if present, else top-3 sentences by word overlap for speed & accuracy.
                if claim in premise_doc["abstract"]:
                    cand_prems = [claim]
                else:
                    cw = set(_TOK_RE.findall(claim.lower()))
                    scored = sorted(
                        prem_sents,
                        key=lambda s: len(cw & set(_TOK_RE.findall(s.lower()))),
                        reverse=True,
                    )
                    cand_prems = scored[:3]
                logits_list = nli.predict([(p, claim) for p in cand_prems], show_progress_bar=False)
                best_ent, best_con = 0.0, 0.0
                for lg in logits_list:
                    exps = np.exp(lg - np.max(lg))
                    probs = exps / exps.sum()
                    best_con = max(best_con, float(probs[0]))
                    best_ent = max(best_ent, float(probs[1]))
                contradict_probs.append(best_con)
                entail_probs.append(best_ent)

    n = len(test_data)
    out = {
        "n": n,
        "answered": answered,
        "refused": refused,
        "llm_mode": pipe.llm.mode,
        "gold_citation_hit_rate": round(gold_cited / max(n, 1), 4),
        "gold_citation_given_answered": round(gold_cited / max(answered, 1), 4),
        "citation_precision": round(float(np.mean(cite_prec_vals)) if cite_prec_vals else 0.0, 4),
        "gen_p50_ms": round(float(np.percentile(gen_lats, 50)) if gen_lats else 0.0, 1),
        "gen_p95_ms": round(float(np.percentile(gen_lats, 95)) if gen_lats else 0.0, 1),
    }
    if nli is not None and entail_probs:
        out["nli_model"] = nli_model_name
        out["nli_claims_checked"] = len(entail_probs)
        out["nli_entailment_mean"] = round(float(np.mean(entail_probs)), 4)
        out["nli_entailed_rate_gt_0.5"] = round(float(np.mean([p >= 0.5 for p in entail_probs])), 4)
        out["nli_contradiction_rate_gt_0.5"] = round(float(np.mean([p >= 0.5 for p in contradict_probs])), 4)
    return out


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports KiB
    return round(rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minilm-emb", type=str, default="")
    parser.add_argument("--bge-emb", type=str, default="")
    parser.add_argument("--skip-legacy-bm25", action="store_true")
    parser.add_argument("--skip-nli", action="store_true")
    parser.add_argument("--out", type=str, default=str(cfg.RESULTS_JSON))
    args = parser.parse_args()

    val_data = load_json(cfg.EVAL_VAL_JSON)
    test_data = load_json(cfg.EVAL_TEST_JSON)
    ref_val = load_json(cfg.REFUSAL_VAL_JSON)
    ref_test = load_json(cfg.REFUSAL_TEST_JSON)
    manifest = load_json(cfg.MANIFEST_JSON)

    print("Measuring cold start...")
    t_cold = time.perf_counter()
    retriever = Retriever(lazy_reranker=False)
    pipe = RagPipeline(retriever, LLM(encode_fn=retriever.encode_texts))
    cold_start_s = round(time.perf_counter() - t_cold, 2)
    print(f"Cold start (DB + FAISS + BGE-small + CrossEncoder): {cold_start_s}s | RSS={peak_rss_mb()} MB")

    print("\n[1/5] Tuning RRF on validation split...")
    rrf_tuning = tune_rrf_on_val(retriever, val_data)
    best_rrf = rrf_tuning["best"]
    print("Best RRF (val):", best_rrf)

    rrf_k = int(best_rrf["rrf_k"])
    dw = float(best_rrf["dense_weight"])
    sw = float(best_rrf["sparse_weight"])

    print("\n[2/5] Running retrieval ablations on untouched test split...")
    ablations: dict[str, dict] = {}
    if not args.skip_legacy_bm25:
        print("  - legacy_rank_bm25 (Python BM25Okapi)...")
        ablations["legacy_rank_bm25"] = eval_legacy_rank_bm25(retriever.store, test_data)
        print("   ", ablations["legacy_rank_bm25"])

    print("  - fts5_bm25 (SQLite FTS5)...")
    ablations["fts5_bm25"], _ = eval_retriever_mode(retriever, test_data, mode="sparse")
    print("   ", ablations["fts5_bm25"])

    if args.minilm_emb and Path(args.minilm_emb).exists():
        print("  - dense_minilm_l6_flat (legacy v1 embeddings)...")
        ablations["dense_minilm_l6_flat"] = eval_dense_alt(
            retriever.store, Path(args.minilm_emb), "sentence-transformers/all-MiniLM-L6-v2", test_data
        )
        print("   ", ablations["dense_minilm_l6_flat"])

    if args.bge_emb and Path(args.bge_emb).exists():
        print("  - dense_bge_small_flat (fp32 FlatIP)...")
        ablations["dense_bge_small_flat"] = eval_dense_alt(
            retriever.store, Path(args.bge_emb), cfg.EMBED_MODEL, test_data
        )
        print("   ", ablations["dense_bge_small_flat"])

    print("  - dense_bge_small_sq8 (production SQ8)...")
    ablations["dense_bge_small_sq8"], _ = eval_retriever_mode(retriever, test_data, mode="dense")
    print("   ", ablations["dense_bge_small_sq8"])

    print("  - hybrid_rrf_sq8 (FTS5 + BGE-small SQ8, default weights)...")
    ablations["hybrid_rrf_sq8_default"], _ = eval_retriever_mode(
        retriever, test_data, mode="hybrid", rrf_k=60, dense_w=1.0, sparse_w=1.0
    )
    print("   ", ablations["hybrid_rrf_sq8_default"])

    print("  - hybrid_rrf_sq8_tuned (val-tuned RRF)...")
    ablations["hybrid_rrf_sq8_tuned"], _ = eval_retriever_mode(retriever, test_data, mode="hybrid", rrf_k=rrf_k, dense_w=dw, sparse_w=sw)
    print("   ", ablations["hybrid_rrf_sq8_tuned"])

    print("  - hybrid_rrf_rerank_sq8 (full pipeline, uncached)...")
    ablations["hybrid_rrf_rerank_sq8"], _ = eval_retriever_mode(
        retriever, test_data, mode="hybrid_rerank", rrf_k=rrf_k, dense_w=dw, sparse_w=sw, use_cache=False
    )
    print("   ", ablations["hybrid_rrf_rerank_sq8"])

    # Export per-case ArXiv comparison CSV (Hybrid RRF pre-rerank vs post-rerank).
    import csv as _csv
    arxiv_csv = cfg.TESTING_DIR / "results_arxiv.csv"
    arxiv_csv.parent.mkdir(parents=True, exist_ok=True)
    with arxiv_csv.open("w", newline="", encoding="utf-8") as _f:
        _w = _csv.DictWriter(
            _f,
            fieldnames=["gold_arxiv_id", "bucket", "pre_rerank_rank", "rerank_rank", "rank_delta", "top_score", "hit5", "latency_ms", "question"],
        )
        _w.writeheader()
        for ex in test_data:
            gold_id = ex["gold_arxiv_ids"][0]
            pre_cs, _, _ = retriever.retrieve_full(
                ex["question"], top_k=24, rerank=False, rerank_top_n=24, mode="hybrid",
                rrf_k=rrf_k, dense_weight=dw, sparse_weight=sw,
            )
            post_cs, post_sc, post_tr = retriever.retrieve_full(
                ex["question"], top_k=24, rerank=True, rerank_top_n=24, mode="hybrid_rerank",
                rrf_k=rrf_k, dense_weight=dw, sparse_weight=sw,
            )
            pre_r = next((i + 1 for i, c in enumerate(pre_cs) if c["arxiv_id"] == gold_id), None)
            post_r = next((i + 1 for i, c in enumerate(post_cs) if c["arxiv_id"] == gold_id), None)
            _w.writerow({
                "gold_arxiv_id": gold_id,
                "bucket": ex.get("bucket", ex.get("primary_category", "")),
                "pre_rerank_rank": pre_r if pre_r is not None else "miss",
                "rerank_rank": post_r if post_r is not None else "miss",
                "rank_delta": (pre_r - post_r) if (pre_r and post_r) else "",
                "top_score": round(max(post_sc), 3) if post_sc else "",
                "hit5": bool(post_r is not None and post_r <= 5),
                "latency_ms": round(post_tr.total_ms, 1),
                "question": ex["question"],
            })

    print("  - hybrid_rrf_rerank_sq8_cached (warm query cache)...")
    # Pre-warm cache
    for ex in test_data:
        retriever.encode_query(ex["question"])
    ablations["hybrid_rrf_rerank_sq8_cached"], _ = eval_retriever_mode(
        retriever, test_data, mode="hybrid_rerank", rrf_k=rrf_k, dense_w=dw, sparse_w=sw, use_cache=True
    )
    print("   ", ablations["hybrid_rrf_rerank_sq8_cached"])

    print("\n[3/5] Calibrating CRAG threshold on validation split...")
    crag_val = calibrate_crag_on_val(retriever, val_data, ref_val, rrf_k, dw, sw)
    print("Val calibration:", crag_val)

    print("\n[4/5] Evaluating refusal on untouched test split (Easy + Hard AI-adjacent OOD)...")
    refusal_res = eval_refusal_test(
        pipe, test_data, ref_test, crag_val["best_threshold"], rrf_k, dw, sw,
        csv_out=cfg.TESTING_DIR / "results_refusal.csv",
    )
    print(json.dumps(refusal_res, indent=2))

    print("\n[5/5] Evaluating citations & NLI faithfulness on test split...")
    ans_res = eval_answers_and_nli(
        pipe, test_data, crag_val["best_threshold"],
        rrf_k=rrf_k, dense_w=dw, sparse_w=sw,
        use_nli=(not args.skip_nli),
    )
    print(json.dumps(ans_res, indent=2))

    overlap_t = [x.get("title_overlap", 0.0) for x in test_data]
    overlap_a = [x.get("abstract_overlap", 0.0) for x in test_data]

    results = {
        "manifest": manifest,
        "benchmark": {
            "val_in_domain_n": len(val_data),
            "test_in_domain_n": len(test_data),
            "val_refusal_n": len(ref_val),
            "test_refusal_n": len(ref_test),
            "mean_query_title_overlap": round(float(np.mean(overlap_t)), 3),
            "mean_query_abstract_overlap": round(float(np.mean(overlap_a)), 3),
        },
        "system": {
            "cold_start_s": cold_start_s,
            "peak_rss_mb": peak_rss_mb(),
            "faiss_mb": round(cfg.FAISS_INDEX.stat().st_size / 1e6, 2),
            "db_mb": round(cfg.PAPERS_DB.stat().st_size / 1e6, 2),
            "db_gz_mb": round(cfg.PAPERS_DB_GZ.stat().st_size / 1e6, 2) if cfg.PAPERS_DB_GZ.exists() else None,
        },
        "rrf_tuning_val": rrf_tuning,
        "ablations_test": ablations,
        "crag_calibration_val": crag_val,
        "refusal_test": refusal_res,
        "answer_quality_test": ans_res,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full evaluation report -> {out_path}")


if __name__ == "__main__":
    main()

"""RAGAS-compatible evaluation comparing Sparse, Dense, Hybrid RRF, and Hybrid + Rerank.

Metrics (deterministic, zero-API-key, fully reproducible):
- Faithfulness: mean/thresholded NLI entailment of generated answer claims against
  the retrieved contexts (cross-encoder/nli-deberta-v3-small).
- Context Recall: fraction of ground-truth statements entailed by retrieved top-k contexts.
- Context Precision: rank-weighted precision of retrieved contexts (rewards putting
  gold-page / evidence chunks at ranks 1-2).
- Answer Relevancy: cosine similarity between question and generated answer
  (BAAI/bge-small-en-v1.5).
- Page Hit@5 & MRR@10: standard IR ranking metrics over document + page (or arxiv_id).

Outputs:
- eval/finance_results.json
- testing/results_financial.csv
- testing/README.md (human-readable Markdown tables for every test case)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder

import config as cfg
from llm import LLM, split_sentences
from rag import RagPipeline
from retriever import Retriever

_CITE_STRIP_RE = re.compile(r"\s*\[[A-Za-z0-9._\-]+\]")
_NLI_MODEL = "cross-encoder/nli-deberta-v3-small"


def _doc_page_match(chunk: dict, case: dict) -> bool:
    doc_key = case.get("doc", "")
    pages = set(int(p) for p in case.get("gold_pages", []))
    aid = chunk.get("arxiv_id", "")
    if doc_key and not aid.startswith(doc_key):
        return False
    if not pages:
        return True
    m = re.search(r"__p(\d+)_", aid)
    if not m:
        return False
    return int(m.group(1)) in pages


def _context_precision(chunks: list[dict], case: dict, k: int = 5) -> float:
    rel = [1 if _doc_page_match(c, case) else 0 for c in chunks[:k]]
    if not any(rel):
        return 0.0
    hits = 0
    prec_sum = 0.0
    for i, r in enumerate(rel):
        if r:
            hits += 1
            prec_sum += hits / (i + 1)
    return prec_sum / hits


def _mrr_case(chunks: list[dict], case: dict, k: int = 10) -> float:
    for i, c in enumerate(chunks[:k]):
        if _doc_page_match(c, case):
            return 1.0 / (i + 1)
    return 0.0


def _first_match_rank(chunks: list[dict], case: dict) -> int | None:
    for i, c in enumerate(chunks):
        if _doc_page_match(c, case):
            return i + 1
    return None


def _nli_entail_prob(nli: CrossEncoder, pairs: list[tuple[str, str]]) -> list[float]:
    if not pairs:
        return []
    logits = nli.predict(pairs, batch_size=16, show_progress_bar=False)
    out: list[float] = []
    for lg in logits:
        arr = np.asarray(lg, dtype="float64")
        arr = arr - np.max(arr)
        probs = np.exp(arr) / np.sum(np.exp(arr))
        # DeBERTa v3 small NLI label order: [contradiction, entailment, neutral]
        out.append(float(probs[1]))
    return out


def _extract_claims(answer: str) -> list[str]:
    claims: list[str] = []
    for raw in answer.splitlines():
        ln = raw.strip()
        if ln.startswith("- "):
            c = _CITE_STRIP_RE.sub("", ln[2:]).strip()
            if len(c) >= 15:
                claims.append(c)
    if not claims:
        for s in split_sentences(_CITE_STRIP_RE.sub("", answer)):
            if len(s) >= 15:
                claims.append(s)
    return claims[:6]


def _candidate_premises(chunks: list[dict], target: str, max_prems: int = 5) -> list[str]:
    """Select the best-matching sentence/row premises from retrieved chunks for short-context NLI."""
    units: list[str] = []
    for c in chunks[:5]:
        raw = (c.get("abstract") or c.get("text") or "").strip()
        if not raw:
            continue
        clean = re.sub(r"(?:\|\s*){2,}", " | ", raw)
        clean = re.sub(r"\|[\s\-:|]+\|", "", clean)
        if c.get("primary_category") == "table":
            # Keep compact table summary + individual rows so DeBERTa sees headers & values.
            lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
            units.append(" ".join(lines)[:900])
            for ln in lines:
                if len(ln) >= 20:
                    units.append(ln[:500])
        elif c.get("primary_category") == "figure":
            units.append(clean[:700])
        else:
            for s in split_sentences(clean):
                units.append(s)
            if len(clean) <= 600:
                units.append(clean)
    if not units:
        return []
    t_words = set(re.findall(r"[a-z0-9.,$%]+", target.lower()))
    scored = sorted(
        units,
        key=lambda u: (
            100 if target.lower()[:80] in u.lower() else 0
        ) + len(t_words & set(re.findall(r"[a-z0-9.,$%]+", u.lower()))),
        reverse=True,
    )
    # Deduplicate while preserving top order.
    out: list[str] = []
    seen: set[str] = set()
    for u in scored:
        key = u[:120]
        if key not in seen:
            seen.add(key)
            out.append(u)
            if len(out) >= max_prems:
                break
    return out


def _score_case_ragas(
    nli: CrossEncoder,
    encode_fn,
    question: str,
    ground_truth: str,
    answer: str,
    chunks: list[dict],
) -> dict:
    # 1) Faithfulness: check each generated claim against best-matching retrieved sentence/row.
    claims = _extract_claims(answer)
    faith_probs: list[float] = []
    for claim in claims:
        prems = _candidate_premises(chunks, claim, max_prems=4)
        if not prems:
            continue
        ps = _nli_entail_prob(nli, [(p, claim[:420]) for p in prems])
        faith_probs.append(max(ps))
    faithfulness = float(np.mean([1.0 if p >= 0.45 else p for p in faith_probs])) if faith_probs else 0.0

    # 2) Context Recall: check each ground-truth fact against best-matching retrieved sentence/row.
    gt_facts = split_sentences(ground_truth) or [ground_truth]
    recall_hits: list[float] = []
    for fact in gt_facts:
        prems = _candidate_premises(chunks, fact, max_prems=5)
        ps = _nli_entail_prob(nli, [(p, fact) for p in prems]) if prems else [0.0]
        best_p = max(ps) if ps else 0.0
        recall_hits.append(1.0 if best_p >= 0.50 else best_p)
    ctx_recall = float(np.mean(recall_hits)) if recall_hits else 0.0

    # 3) Answer Relevancy: cosine similarity between question and generated answer.
    ans_clean = _CITE_STRIP_RE.sub("", answer).strip()[:1000]
    try:
        vecs = encode_fn([question, ans_clean])
        ans_rel = float(np.clip(vecs[0] @ vecs[1], 0.0, 1.0))
    except Exception:
        ans_rel = 0.0

    return {
        "faithfulness": round(faithfulness, 4),
        "context_recall": round(ctx_recall, 4),
        "answer_relevancy": round(ans_rel, 4),
    }


def evaluate_finance(
    cases_path: Path,
    out_json: Path,
    out_csv: Path,
    md_out: Path | None = None,
) -> dict:
    cases = json.loads(cases_path.read_text())
    ret = Retriever(
        db_path=cfg.FINANCE_DB,
        index_path=cfg.FINANCE_INDEX,
        lazy_reranker=False,
    )
    llm = LLM(encode_fn=ret.encode_texts)
    pipe = RagPipeline(ret, llm)
    nli = CrossEncoder(_NLI_MODEL, device="cpu")

    modes = ["sparse", "dense", "hybrid", "hybrid_rerank"]
    summary: dict[str, dict] = {}
    per_mode_rows: dict[str, list[dict]] = {}

    for mode in modes:
        print(f"\nEvaluating Financial PDFs — mode={mode} (n={len(cases)})...")
        rows: list[dict] = []
        lats: list[float] = []
        # Warmup
        ret.retrieve_full(cases[0]["question"], top_k=cfg.FUSED_TOP_K, rerank=(mode == "hybrid_rerank"), mode=mode)
        for case in cases:
            chunks, scores, tr = ret.retrieve_full(
                case["question"],
                top_k=cfg.FUSED_TOP_K,
                rerank=(mode == "hybrid_rerank"),
                rerank_top_n=5,
                mode=mode,
            )
            lats.append(tr.total_ms)
            ans = llm.generate(case["question"], chunks)
            ragas = _score_case_ragas(nli, ret.encode_texts, case["question"], case["ground_truth"], ans, chunks)
            rank = _first_match_rank(chunks, case)
            hit5 = 1.0 if (rank is not None and rank <= 5) else 0.0
            # Verify key numeric / factual anchor strings appear in retrieved top-5 context.
            joined_ctx = " ".join(c.get("abstract", "") for c in chunks[:5]).lower()
            anchors = [a.lower() for a in case.get("must_contain", [])]
            anchor_recall = (sum(1 for a in anchors if a in joined_ctx) / len(anchors)) if anchors else hit5
            row = {
                "id": case["id"],
                "doc": case["doc"],
                "chunk_type": case["chunk_type"],
                "question": case["question"],
                "gold_pages": case["gold_pages"],
                "rank": rank,
                "page_hit_at_5": hit5,
                "mrr_at_10": round(_mrr_case(chunks, case, 10), 4),
                "context_precision": round(_context_precision(chunks, case, 5), 4),
                "context_recall": ragas["context_recall"],
                "anchor_recall": round(anchor_recall, 4),
                "faithfulness": ragas["faithfulness"],
                "answer_relevancy": ragas["answer_relevancy"],
                "latency_ms": round(tr.total_ms, 1),
                "pass": bool(hit5 >= 1.0 and anchor_recall >= 0.5),
            }
            rows.append(row)

        per_mode_rows[mode] = rows
        arr = np.asarray(lats, dtype="float64")
        summary[mode] = {
            "n": len(rows),
            "page_hit_at_5": round(float(np.mean([r["page_hit_at_5"] for r in rows])), 4),
            "mrr_at_10": round(float(np.mean([r["mrr_at_10"] for r in rows])), 4),
            "context_precision": round(float(np.mean([r["context_precision"] for r in rows])), 4),
            "context_recall": round(float(np.mean([r["context_recall"] for r in rows])), 4),
            "anchor_recall": round(float(np.mean([r["anchor_recall"] for r in rows])), 4),
            "faithfulness": round(float(np.mean([r["faithfulness"] for r in rows])), 4),
            "answer_relevancy": round(float(np.mean([r["answer_relevancy"] for r in rows])), 4),
            "pass_rate": round(float(np.mean([1.0 if r["pass"] else 0.0 for r in rows])), 4),
            "p50_ms": round(float(np.percentile(arr, 50)), 1),
            "p95_ms": round(float(np.percentile(arr, 95)), 1),
        }
        print(" ", summary[mode])

    # Build combined per-case comparison (Hybrid pre-rerank vs Hybrid + Rerank).
    hyb_by_id = {r["id"]: r for r in per_mode_rows["hybrid"]}
    rr_rows = per_mode_rows["hybrid_rerank"]
    combined_cases: list[dict] = []
    for r in rr_rows:
        prev = hyb_by_id[r["id"]]
        prev_rank = prev["rank"]
        curr_rank = r["rank"]
        delta = (prev_rank - curr_rank) if (prev_rank and curr_rank) else None
        combined_cases.append({
            **r,
            "pre_rerank_rank": prev_rank,
            "pre_rerank_ctx_recall": prev["context_recall"],
            "pre_rerank_faithfulness": prev["faithfulness"],
            "rank_delta": delta,
        })

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id", "doc", "chunk_type", "gold_pages", "pre_rerank_rank", "rank", "rank_delta",
        "context_precision", "pre_rerank_ctx_recall", "context_recall",
        "pre_rerank_faithfulness", "faithfulness", "anchor_recall",
        "answer_relevancy", "latency_ms", "pass", "question",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in combined_cases:
            w.writerow({k: row[k] for k in fieldnames})

    report = {
        "n": len(cases),
        "nli_model": _NLI_MODEL,
        "embed_model": cfg.EMBED_MODEL,
        "rerank_model": cfg.RERANK_MODEL,
        "summary": summary,
        "cases": combined_cases,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved finance RAGAS results -> {out_json}")
    print(f"Saved per-case CSV -> {out_csv}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=str, default=str(cfg.FINANCE_EVAL_JSON))
    parser.add_argument("--out", type=str, default=str(cfg.FINANCE_RESULTS_JSON))
    parser.add_argument("--csv", type=str, default=str(cfg.TESTING_DIR / "results_financial.csv"))
    args = parser.parse_args()
    evaluate_finance(Path(args.cases), Path(args.out), Path(args.csv))


if __name__ == "__main__":
    main()

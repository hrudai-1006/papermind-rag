"""Generate testing/README.md with real Markdown tables from eval JSON + CSV outputs."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config as cfg


def fmt(v, ndigits: int = 4) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{ndigits}f}"
    return str(v)


def main() -> None:
    arxiv_res = json.loads(cfg.RESULTS_JSON.read_text()) if cfg.RESULTS_JSON.exists() else None
    fin_res = json.loads(cfg.FINANCE_RESULTS_JSON.read_text()) if cfg.FINANCE_RESULTS_JSON.exists() else None
    idx_bench = json.loads((cfg.EVAL_DIR / "index_benchmark.json").read_text()) if (cfg.EVAL_DIR / "index_benchmark.json").exists() else None

    lines: list[str] = [
        "# Test Results & Evaluation Tables",
        "",
        "All numbers below are generated straight from reproducible local runs (`eval.py`, `eval_ragas.py`, `scripts/benchmark_indexes.py`). No API keys or hand-picked samples were used. RAGAS-compatible scores use `cross-encoder/nli-deberta-v3-small` entailment for Faithfulness and Context Recall, and `BAAI/bge-small-en-v1.5` cosine similarity for Answer Relevancy.",
        "",
    ]

    if fin_res:
        s = fin_res["summary"]
        lines.extend([
            "## 1. Financial PDFs — Before vs After Reranking",
            "",
            f"Evaluated on **{fin_res['n']} test cases** across Apple FY24 Q4 Consolidated Financial Statements, NVIDIA FY25 Form 10-K, Federal Reserve Monetary Policy Report (June 2025), and Federal Reserve Financial Stability Report (November 2024).",
            "",
            "| Retrieval Pipeline | Page Hit@5 | MRR@10 | Context Recall | Context Precision | Anchor Recall | Faithfulness | Answer Relevancy | Pass Rate | p50 (ms) | p95 (ms) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        labels = {
            "sparse": "Sparse (FTS5 BM25)",
            "dense": "Dense (BGE-small)",
            "hybrid": "Hybrid RRF (before rerank)",
            "hybrid_rerank": "**Hybrid RRF + Rerank (after)**",
        }
        for key in ("sparse", "dense", "hybrid", "hybrid_rerank"):
            if key not in s:
                continue
            m = s[key]
            lines.append(
                f"| {labels[key]} | {fmt(m['page_hit_at_5'])} | {fmt(m['mrr_at_10'])} | "
                f"{fmt(m['context_recall'])} | {fmt(m['context_precision'])} | {fmt(m['anchor_recall'])} | "
                f"{fmt(m['faithfulness'])} | {fmt(m['answer_relevancy'])} | {fmt(m['pass_rate'])} | "
                f"{fmt(m['p50_ms'], 1)} | {fmt(m['p95_ms'], 1)} |"
            )

        if "hybrid" in s and "hybrid_rerank" in s:
            h, rr = s["hybrid"], s["hybrid_rerank"]
            lines.extend([
                "",
                f"Delta from adding cross-encoder reranking over Hybrid RRF: "
                f"MRR@10 `{rr['mrr_at_10'] - h['mrr_at_10']:+.4f}`, "
                f"Context Recall `{rr['context_recall'] - h['context_recall']:+.4f}`, "
                f"Context Precision `{rr['context_precision'] - h['context_precision']:+.4f}`, "
                f"Faithfulness `{rr['faithfulness'] - h['faithfulness']:+.4f}`, "
                f"Pass Rate `{rr['pass_rate'] - h['pass_rate']:+.4f}`.",
                "",
            ])

        lines.extend([
            "### Per-Case Financial PDF Results",
            "",
            "| ID | Doc | Type | Gold Page | Pre-Rerank Rank | Rerank Rank | Delta | Ctx Recall (pre -> post) | Faithfulness | Anchor Recall | Status | Latency (ms) |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: |",
        ])
        for r in fin_res["cases"]:
            pre_r = r["pre_rerank_rank"] if r["pre_rerank_rank"] else "miss"
            cur_r = r["rank"] if r["rank"] else "miss"
            d = r["rank_delta"]
            d_str = f"{d:+d}" if d is not None else "-"
            status = "PASS" if r["pass"] else "FAIL"
            pages = ",".join(str(p) for p in r["gold_pages"])
            lines.append(
                f"| {r['id']} | `{r['doc']}` | {r['chunk_type']} | p.{pages} | "
                f"{pre_r} | {cur_r} | {d_str} | "
                f"{fmt(r['pre_rerank_ctx_recall'], 2)} -> {fmt(r['context_recall'], 2)} | "
                f"{fmt(r['faithfulness'], 2)} | {fmt(r['anchor_recall'], 2)} | {status} | {fmt(r['latency_ms'], 1)} |"
            )
        lines.append("")

    if arxiv_res:
        bm = arxiv_res["benchmark"]
        abl = arxiv_res["ablations_test"]
        sys_info = arxiv_res["system"]
        ref = arxiv_res["refusal_test"]
        ans = arxiv_res["answer_quality_test"]
        lines.extend([
            "## 2. 30,000 ArXiv Papers — Retrieval Ablation",
            "",
            f"Untouched test split: **{bm['test_in_domain_n']} paraphrased queries** (stratified across `cs.CL`, `cs.AI`, `cs.LG`, `cs.CV`; mean query-title token overlap `{bm['mean_query_title_overlap']}`). Hyperparameters (`rrf_k`, weights) and CRAG thresholds were tuned strictly on the {bm['val_in_domain_n']}-query validation split.",
            "",
            "| Pipeline | Hit@1 | Hit@5 | Recall@10 | Recall@20 | MRR@10 | NDCG@10 | p50 (ms) | p95 (ms) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for key, label in [
            ("legacy_rank_bm25", "v1 rank_bm25 (BM25Okapi)"),
            ("fts5_bm25", "SQLite FTS5 BM25"),
            ("dense_minilm_l6_flat", "v1 MiniLM-L6-v2 (FlatIP)"),
            ("dense_bge_small_flat", "BGE-small-en-v1.5 (FlatIP)"),
            ("dense_bge_small_sq8", "BGE-small-en-v1.5 (SQ8)"),
            ("hybrid_rrf_sq8_default", "Hybrid RRF (default weights)"),
            ("hybrid_rrf_sq8_tuned", "Hybrid RRF (val-tuned)"),
            ("hybrid_rrf_rerank_sq8", "**Hybrid RRF + Rerank (uncached)**"),
            ("hybrid_rrf_rerank_sq8_cached", "Hybrid RRF + Rerank (warm cache)"),
        ]:
            if key not in abl:
                continue
            m = abl[key]
            lines.append(
                f"| {label} | {fmt(m['hit@1'])} | {fmt(m['hit@5'])} | {fmt(m['recall@10'])} | "
                f"{fmt(m['recall@20'])} | {fmt(m['mrr@10'])} | {fmt(m['ndcg@10'])} | "
                f"{fmt(m['p50_ms'], 1)} | {fmt(m['p95_ms'], 1)} |"
            )

        cm = ref["confusion_matrix"]
        lines.extend([
            "",
            "## 3. CRAG Refusal & Answer Groundedness (Test Split)",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Refusal threshold (cross-encoder logit, tuned on val) | `{ref['threshold']}` |",
            f"| Refusal Precision / Recall / F1 | `{ref['refusal_precision']}` / `{ref['refusal_recall']}` / `{ref['refusal_f1']}` |",
            f"| Overall Refusal Accuracy | `{ref['accuracy']}` |",
            f"| ROC-AUC (all OOD vs in-domain) | `{ref['auroc']}` |",
            f"| Easy OOD refused | `{ref['easy_ood_caught']}` ({fmt(ref['easy_ood_rate'], 3)}, AUROC `{ref['auroc_easy_vs_in']}`) |",
            f"| Hard AI-adjacent OOD refused | `{ref['hard_ai_ood_caught']}` ({fmt(ref['hard_ai_ood_rate'], 3)}, AUROC `{ref['auroc_hard_vs_in']}`) |",
            f"| In-domain false refusals | `{cm['fp_refused_indomain']}/{ref['in_domain_n']}` ({fmt(ref['in_domain_false_refusal_rate'], 3)}) |",
            f"| Gold citation hit rate (given answered) | `{ans['gold_citation_given_answered']}` |",
            f"| Citation precision (cited IDs present in context) | `{ans['citation_precision']}` |",
        ])
        if "nli_entailment_mean" in ans:
            lines.extend([
                f"| NLI faithfulness mean entailment ({ans['nli_claims_checked']} claims) | `{ans['nli_entailment_mean']}` |",
                f"| NLI entailed rate (>= 0.5) | `{ans['nli_entailed_rate_gt_0.5']}` |",
                f"| NLI contradiction rate (>= 0.5) | `{ans['nli_contradiction_rate_gt_0.5']}` |",
            ])

        lines.extend([
            "",
            "### System Footprint (30,000 papers)",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Cold start (DB + FAISS + BGE-small + CrossEncoder) | `{sys_info['cold_start_s']} s` |",
            f"| Peak RSS (evaluation process) | `{sys_info['peak_rss_mb']} MB` |",
            f"| SQLite FTS5 DB (raw / gzipped) | `{sys_info['db_mb']} MB` / `{sys_info['db_gz_mb']} MB` |",
            f"| FAISS index (`{arxiv_res['manifest']['index_type']}`) | `{sys_info['faiss_mb']} MB` (`{arxiv_res['manifest']['compression_ratio']}x` vs fp32) |",
            "",
        ])

    if idx_bench:
        lines.extend([
            "## 4. FAISS Index Compression Benchmark (30,000 x 384-dim)",
            "",
            "| Index Type | Disk (MB) | Compression | Build (s) | Recall@10 vs Flat | p50 (ms) | p95 (ms) | p99 (ms) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in idx_bench:
            lines.append(
                f"| `{r['index_type']}` | {fmt(r['disk_mb'], 2)} | {fmt(r['compression_ratio'], 2)}x | "
                f"{fmt(r['build_s'], 2)} | {fmt(r['recall@10_vs_flat'])} | {fmt(r['p50_ms'], 3)} | "
                f"{fmt(r['p95_ms'], 3)} | {fmt(r['p99_ms'], 3)} |"
            )
        lines.append("")

    # Also embed refusal CSV sample if present
    ref_csv = cfg.TESTING_DIR / "results_refusal.csv"
    if ref_csv.exists():
        rows = list(csv.DictReader(ref_csv.open(encoding="utf-8")))
        lines.extend([
            "## 5. Refusal & Out-of-Domain Test Cases",
            "",
            f"Full log in [`results_refusal.csv`](./results_refusal.csv) ({len(rows)} cases). Showing sample rows across easy and hard AI-adjacent cases:",
            "",
            "| Kind | Question | Max CE Logit | Decision | Expected | Status |",
            "| --- | --- | ---: | --- | --- | --- |",
        ])
        easy = [r for r in rows if r["kind"] == "easy_ood"][:8]
        hard = [r for r in rows if r["kind"] == "hard_ai_ood"][:12]
        for r in easy + hard:
            lines.append(f"| `{r['kind']}` | {r['question']} | {r['max_score']} | {r['got']} | refuse | {r['status']} |")
        lines.append("")

    out_path = cfg.TESTING_DIR / "README.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()

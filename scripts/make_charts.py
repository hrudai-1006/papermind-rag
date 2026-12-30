"""Generate clean matplotlib charts for README from real eval JSON artifacts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config as cfg

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.5,
    "axes.edgecolor": "#d4d1c7",
    "axes.linewidth": 0.8,
    "figure.facecolor": "#faf9f6",
    "axes.facecolor": "#ffffff",
})


def chart_arxiv_ablation(res: dict, out_path: Path) -> None:
    abl = res["ablations_test"]
    ordered = [
        ("legacy_rank_bm25", "v1 BM25Okapi\n(126 ms)"),
        ("fts5_bm25", "SQLite FTS5\n(35 ms)"),
        ("dense_minilm_l6_flat", "v1 MiniLM-L6"),
        ("dense_bge_small_flat", "BGE-small Flat\n(46.1 MB)"),
        ("dense_bge_small_sq8", "BGE-small SQ8\n(11.5 MB)"),
        ("hybrid_rrf_sq8_default", "Hybrid RRF\n(74 ms)"),
        ("hybrid_rrf_rerank_sq8", "Hybrid + Rerank\n(1117 ms)"),
    ]
    rows = [(label, abl[key]) for key, label in ordered if key in abl]
    labels = [r[0] for r in rows]
    hit5 = [r[1]["hit@5"] for r in rows]
    mrr10 = [r[1]["mrr@10"] for r in rows]
    ndcg10 = [r[1]["ndcg@10"] for r in rows]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.2, 4.9), dpi=160)
    b1 = ax.bar(x - w, hit5, w, label="Hit@5", color="#0f4c81")
    b2 = ax.bar(x, mrr10, w, label="MRR@10", color="#0d9488")
    b3 = ax.bar(x + w, ndcg10, w, label="NDCG@10", color="#d97706")
    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            ax.annotate(
                f"{h:.2f}",
                (rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=7.2,
                color="#333338",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.84, 1.015)
    ax.set_ylabel("Score (y-axis starts at 0.84)")
    ax.set_title(
        f"30,000 ArXiv Papers — Retrieval Ablation (test n={res['benchmark']['test_in_domain_n']})",
        fontweight="bold",
        pad=28,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def chart_finance_ragas(fin: dict, out_path: Path) -> None:
    summ = fin["summary"]
    ordered = [
        ("dense", "Dense only\n(BGE-small)"),
        ("sparse", "Sparse only\n(FTS5 BM25)"),
        ("hybrid", "Hybrid RRF\n(before rerank)"),
        ("hybrid_rerank", "Hybrid + Rerank\n(after rerank)"),
    ]
    rows = [(label, summ[k]) for k, label in ordered if k in summ]
    labels = [r[0] for r in rows]
    mrr = [r[1]["mrr_at_10"] for r in rows]
    ctx_prec = [r[1]["context_precision"] for r in rows]
    anchor = [r[1]["anchor_recall"] for r in rows]
    ctx_rec = [r[1]["context_recall"] for r in rows]

    x = np.arange(len(labels))
    w = 0.19
    fig, ax = plt.subplots(figsize=(9.4, 4.7), dpi=160)
    b1 = ax.bar(x - 1.5 * w, mrr, w, label="MRR@10", color="#0f4c81")
    b2 = ax.bar(x - 0.5 * w, ctx_prec, w, label="Context Precision", color="#0d9488")
    b3 = ax.bar(x + 0.5 * w, ctx_rec, w, label="Context Recall (NLI)", color="#d97706")
    b4 = ax.bar(x + 1.5 * w, anchor, w, label="Anchor Recall (exact nums)", color="#166534")
    for bars in (b1, b2, b3, b4):
        for rect in bars:
            h = rect.get_height()
            ax.annotate(
                f"{h:.2f}",
                (rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=7.3,
                color="#333338",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title(
        f"Financial PDFs (tables & charts) — Before vs After Reranking (n={fin['n']})",
        fontweight="bold",
        pad=28,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if cfg.RESULTS_JSON.exists():
        chart_arxiv_ablation(json.loads(cfg.RESULTS_JSON.read_text()), cfg.ASSETS_DIR / "ablation_arxiv.png")
        print("Wrote assets/ablation_arxiv.png")
    if cfg.FINANCE_RESULTS_JSON.exists():
        chart_finance_ragas(json.loads(cfg.FINANCE_RESULTS_JSON.read_text()), cfg.ASSETS_DIR / "rerank_ragas_finance.png")
        print("Wrote assets/rerank_ragas_finance.png")


if __name__ == "__main__":
    main()

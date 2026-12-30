"""Benchmark FAISS index variants (FlatIP, SQ8, IVF-SQ8, HNSW-SQ8, IVF-PQ) on the 30k vectors."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config as cfg
from ingest import build_faiss_index


def percentile(vals: list[float], p: float) -> float:
    return float(np.percentile(np.asarray(vals, dtype="float64"), p))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb", type=str, required=True, help="Path to float32 passage embeddings (.npy).")
    parser.add_argument("--out", type=str, default=str(cfg.EVAL_DIR / "index_benchmark.json"))
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    emb = np.load(args.emb).astype("float32")
    eval_qs = json.loads(cfg.EVAL_TEST_JSON.read_text())
    questions = [f"{cfg.EMBED_QUERY_PREFIX}{x['question']}" for x in eval_qs]

    model = SentenceTransformer(cfg.EMBED_MODEL, device=cfg.INFER_DEVICE)
    q_vecs = np.ascontiguousarray(
        model.encode(questions, normalize_embeddings=True, convert_to_numpy=True),
        dtype="float32",
    )

    flat = build_faiss_index(emb, "flat")
    _, gold_nn = flat.search(q_vecs, args.k)
    gold_sets = [set(int(i) for i in row) for row in gold_nn]

    raw_bytes = int(emb.nbytes)
    results: list[dict] = []

    with tempfile.TemporaryDirectory() as tmp:
        for idx_type in ("flat", "sq8", "ivf_sq8", "hnsw_sq8", "ivf_pq"):
            t0 = time.perf_counter()
            idx = build_faiss_index(emb, idx_type)
            build_s = time.perf_counter() - t0
            p = Path(tmp) / f"{idx_type}.index"
            faiss.write_index(idx, str(p))
            disk_bytes = p.stat().st_size

            # Warmup
            for q in q_vecs[:10]:
                idx.search(q[None, :], args.k)

            # Single-query latency across all test queries
            lats: list[float] = []
            recalls: list[float] = []
            for qi, q in enumerate(q_vecs):
                t = time.perf_counter()
                _, ids = idx.search(q[None, :], args.k)
                lats.append((time.perf_counter() - t) * 1000)
                got = set(int(i) for i in ids[0] if i >= 0)
                recalls.append(len(got & gold_sets[qi]) / args.k)

            row = {
                "index_type": idx_type,
                "disk_mb": round(disk_bytes / 1e6, 2),
                "compression_ratio": round(raw_bytes / disk_bytes, 2),
                "build_s": round(build_s, 2),
                f"recall@{args.k}_vs_flat": round(float(np.mean(recalls)), 4),
                "p50_ms": round(percentile(lats, 50), 3),
                "p95_ms": round(percentile(lats, 95), 3),
                "p99_ms": round(percentile(lats, 99), 3),
            }
            results.append(row)
            print(row)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved index benchmark -> {out_path}")


if __name__ == "__main__":
    main()

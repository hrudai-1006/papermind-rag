"""Crash-safe, length-sorted sharded embedding builder for MPS/CUDA/CPU."""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config as cfg


def encode_chunk(texts: list[str], model_name: str, batch_size: int, max_seq: int, prefer_mps: bool = True) -> np.ndarray:
    devices = (["mps", "cpu"] if (prefer_mps and torch.backends.mps.is_available()) else ["cpu"])
    if torch.cuda.is_available():
        devices = ["cuda", "cpu"]
    for dev in devices:
        try:
            kwargs = {"model_kwargs": {"torch_dtype": torch.float16}} if dev == "mps" else {}
            model = SentenceTransformer(model_name, device=dev, **kwargs)
            model.max_seq_length = max_seq
            out = model.encode(
                texts,
                batch_size=(batch_size if dev != "cpu" else 64),
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            if dev == "mps":
                torch.mps.synchronize()
            del model
            if dev == "mps":
                torch.mps.empty_cache()
            return np.asarray(out, dtype="float32")
        except RuntimeError as e:
            print(f"  [{dev}] failed ({str(e)[:90]}), falling back...", flush=True)
            if dev == "mps":
                torch.mps.empty_cache()
            continue
    raise RuntimeError("All devices failed during encoding")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=cfg.EMBED_MODEL)
    parser.add_argument("--out-npy", type=str, required=True)
    parser.add_argument("--shard-dir", type=str, required=True)
    parser.add_argument("--shard-size", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-seq", type=int, default=320)
    parser.add_argument("--build-index", action="store_true")
    parser.add_argument("--index-type", type=str, default="sq8")
    args = parser.parse_args()

    conn = sqlite3.connect(str(cfg.PAPERS_DB))
    rows = conn.execute("SELECT id, title, abstract, year, primary_category, categories, published FROM papers ORDER BY id").fetchall()
    conn.close()
    n = len(rows)
    texts = [f"Title: {r[1]}\nAbstract: {r[2]}" for r in rows]

    # Sort globally by char length so every batch has near-zero padding overhead.
    order = np.argsort([len(t) for t in texts])
    shard_dir = Path(args.shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    # Load model once per device; re-create only on OOM fallback.
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    use_fp16 = dev == "mps"
    model = SentenceTransformer(
        args.model,
        device=dev,
        **({"model_kwargs": {"torch_dtype": torch.float16}} if use_fp16 else {}),
    )
    model.max_seq_length = args.max_seq

    t0_all = time.perf_counter()
    shard_paths: list[Path] = []
    n_shards = (n + args.shard_size - 1) // args.shard_size
    for si in range(n_shards):
        lo = si * args.shard_size
        hi = min(n, lo + args.shard_size)
        sp = shard_dir / f"shard_{si:03d}.npy"
        shard_paths.append(sp)
        if sp.exists():
            print(f"[{si+1}/{n_shards}] cached {sp.name}", flush=True)
            continue
        sub_texts = [texts[int(idx)] for idx in order[lo:hi]]
        t_s = time.perf_counter()
        try:
            vec = model.encode(
                sub_texts,
                batch_size=(args.batch_size if dev != "cpu" else 64),
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            if dev == "mps":
                torch.mps.synchronize()
                torch.mps.empty_cache()
            vec = np.asarray(vec, dtype="float32")
        except RuntimeError as e:
            print(f"[{si+1}/{n_shards}] {dev} OOM ({str(e)[:60]}), retrying on CPU...", flush=True)
            if dev == "mps":
                torch.mps.empty_cache()
            vec = encode_chunk(sub_texts, args.model, batch_size=32, max_seq=args.max_seq, prefer_mps=False)
        np.save(sp, vec)
        el = time.perf_counter() - t_s
        print(f"[{si+1}/{n_shards}] embedded {hi-lo} docs in {el:.1f}s ({(hi-lo)/el:.1f} docs/s)", flush=True)

    emb_sorted = np.vstack([np.load(sp) for sp in shard_paths]).astype("float32")
    emb = np.empty_like(emb_sorted, dtype="float32")
    emb[order] = emb_sorted
    emb = np.ascontiguousarray(emb, dtype="float32")
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-12)
    Path(args.out_npy).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out_npy, emb)
    total_s = time.perf_counter() - t0_all
    print(f"DONE {args.model}: {emb.shape} saved to {args.out_npy} in {total_s:.1f}s", flush=True)

    if args.build_index:
        import faiss
        from ingest import build_faiss_index, sha256_file
        t_idx = time.perf_counter()
        idx = build_faiss_index(emb, args.index_type)
        faiss.write_index(idx, str(cfg.FAISS_INDEX))
        idx_s = time.perf_counter() - t_idx
        idx_bytes = cfg.FAISS_INDEX.stat().st_size
        db_bytes = cfg.PAPERS_DB.stat().st_size
        gz_bytes = cfg.PAPERS_DB_GZ.stat().st_size if cfg.PAPERS_DB_GZ.exists() else None
        year_counts = dict(sorted(collections.Counter(r[3] for r in rows).items()))
        prim_counts = dict(collections.Counter(r[4] for r in rows).most_common())
        cs_cl_count = sum(1 for r in rows if "cs.CL" in (r[5] or "").split())
        manifest = {
            "corpus_size": n,
            "source": f"{cfg.HF_DATASET_ID}/{cfg.HF_DATASET_FILE}",
            "seed": cfg.INGEST_SEED,
            "year_counts": year_counts,
            "primary_categories": prim_counts,
            "cs_cl_tagged": cs_cl_count,
            "date_range": [min(r[6] for r in rows), max(r[6] for r in rows)],
            "embed_model": args.model,
            "embed_dim": int(emb.shape[1]),
            "max_seq_length": args.max_seq,
            "embed_time_s": round(total_s, 2),
            "index_type": args.index_type,
            "index_build_s": round(idx_s, 2),
            "faiss_bytes": idx_bytes,
            "fp32_raw_bytes": int(emb.nbytes),
            "compression_ratio": round(emb.nbytes / idx_bytes, 2),
            "db_bytes": db_bytes,
            "db_gz_bytes": gz_bytes,
            "faiss_sha256": sha256_file(cfg.FAISS_INDEX),
            "db_sha256": sha256_file(cfg.PAPERS_DB),
            "built_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        cfg.MANIFEST_JSON.write_text(json.dumps(manifest, indent=2))
        print(f"Built FAISS {args.index_type}: {idx_bytes/1e6:.2f} MB ({emb.nbytes/idx_bytes:.2f}x smaller than fp32)")


if __name__ == "__main__":
    main()

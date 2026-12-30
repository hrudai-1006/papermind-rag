"""Download the 4 public financial PDFs used to build index/finance.db."""
from __future__ import annotations

import urllib.request
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config as cfg
from pdf_ingest import KNOWN_DOCS


def main() -> None:
    out_dir: Path = cfg.FINANCE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, meta in KNOWN_DOCS.items():
        dest = out_dir / fname
        if dest.exists() and dest.stat().st_size > 0:
            print(f"Already present: {fname} ({dest.stat().st_size / 1e6:.2f} MB)")
            continue
        req = urllib.request.Request(meta["url"], headers={"User-Agent": "PaperMind-RAG-Research/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        dest.write_bytes(data)
        print(f"Downloaded {fname}: {len(data) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()

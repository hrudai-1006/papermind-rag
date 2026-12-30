"""Shared configuration for PaperMind."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
if sys.platform == "darwin":
    # Avoid libomp double-init abort when conda PyTorch and PyPI faiss-cpu coexist on macOS.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# Corpus & ingestion
ARXIV_CATEGORIES = ["cs.AI", "cs.LG", "cs.CL", "cs.CV", "stat.ML"]
CORPUS_SIZE = int(os.getenv("CORPUS_SIZE", "30000"))
HF_DATASET_ID = "obswork/arxiv-ai-ml-100k-papers"
HF_DATASET_FILE = "metadata.parquet"
INGEST_SEED = 42

# Models
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
    if "bge-" in EMBED_MODEL.lower()
    else ""
)
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
LOCAL_LLM = os.getenv("LOCAL_LLM", "")  # optional, e.g. google/flan-t5-base

# Paths
DATA_DIR = ROOT / "data"
INDEX_DIR = ROOT / "index"
EVAL_DIR = ROOT / "eval"
ASSETS_DIR = ROOT / "assets"

PAPERS_DB = INDEX_DIR / "papers.db"
PAPERS_DB_GZ = INDEX_DIR / "papers.db.gz"
FAISS_INDEX = INDEX_DIR / "faiss.index"
MANIFEST_JSON = INDEX_DIR / "manifest.json"

FINANCE_DIR = DATA_DIR / "financial_pdfs"
UPLOADS_DIR = DATA_DIR / "uploads"
FINANCE_DB = INDEX_DIR / "finance.db"
FINANCE_INDEX = INDEX_DIR / "finance.index"
FINANCE_MANIFEST = INDEX_DIR / "finance_manifest.json"

TESTING_DIR = ROOT / "testing"
FRONTEND_DIR = ROOT / "frontend"

EVAL_VAL_JSON = DATA_DIR / "eval_val.json"
EVAL_TEST_JSON = DATA_DIR / "eval_test.json"
REFUSAL_VAL_JSON = DATA_DIR / "refusal_val.json"
REFUSAL_TEST_JSON = DATA_DIR / "refusal_test.json"
FINANCE_EVAL_JSON = TESTING_DIR / "financial_cases.json"
RESULTS_JSON = EVAL_DIR / "results.json"
FINANCE_RESULTS_JSON = EVAL_DIR / "finance_results.json"

# LLM providers (optional; zero-key extractive synthesis works out of the box)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
HF_TOKEN = os.getenv("HF_TOKEN", "")
HF_MODEL = os.getenv("HF_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "")

# Retrieval & fusion defaults (tuned on held-out validation split)
DENSE_TOP_K = int(os.getenv("DENSE_TOP_K", "60"))
SPARSE_TOP_K = int(os.getenv("SPARSE_TOP_K", "60"))
FUSED_TOP_K = int(os.getenv("FUSED_TOP_K", "32"))
TOP_K = FUSED_TOP_K
RRF_K = int(os.getenv("RRF_K", "60"))
RRF_DENSE_WEIGHT = float(os.getenv("RRF_DENSE_WEIGHT", "1.0"))
RRF_SPARSE_WEIGHT = float(os.getenv("RRF_SPARSE_WEIGHT", "1.0"))

RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", "5"))
RERANK_MAX_LENGTH = int(os.getenv("RERANK_MAX_LENGTH", "512"))
RERANK_BATCH_SIZE = int(os.getenv("RERANK_BATCH_SIZE", "16"))
INFER_DEVICE = os.getenv("INFER_DEVICE", "cpu")
QUERY_CACHE_SIZE = int(os.getenv("QUERY_CACHE_SIZE", "256"))

# FAISS search parameter (used when index supports nprobe / efSearch)
FAISS_NPROBE = int(os.getenv("FAISS_NPROBE", "32"))
FAISS_EF_SEARCH = int(os.getenv("FAISS_EF_SEARCH", "64"))

# CRAG relevance thresholds (cross-encoder logits; calibrated on val split)
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.0"))
AMBIGUOUS_LOW = float(os.getenv("AMBIGUOUS_LOW", "-2.5"))
AMBIGUOUS_HIGH = float(os.getenv("AMBIGUOUS_HIGH", "1.5"))

for d in (DATA_DIR, INDEX_DIR, EVAL_DIR, ASSETS_DIR):
    d.mkdir(parents=True, exist_ok=True)

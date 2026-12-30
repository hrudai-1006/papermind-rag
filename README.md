# PaperMind

A hybrid RAG system built to go beyond basic vector search ("embed chunks, stick them in FAISS, call an LLM"). It serves two very different corpora behind one FastAPI backend, a clean web UI, and a Docker setup:

1. **30,000 ArXiv AI/ML papers** (`cs.AI`, `cs.LG`, `cs.CV`, `stat.ML`, plus 5,700 tagged `cs.CL`, 2022–2025) indexed with SQLite FTS5 BM25 and an 8-bit quantized FAISS index (`4.00x` smaller than float32).
2. **Messy financial PDFs** (284 pages across Apple's FY24 Q4 statements, NVIDIA's FY25 Form 10-K, the June 2025 Federal Reserve Monetary Policy Report, and the November 2024 Financial Stability Report) parsed into structured Markdown tables, figure/chart captions, and prose with page links. You can also upload your own PDF straight from the UI.

![PaperMind UI screenshot](assets/screenshot.png)

## Why I built it this way

Standard dense-only retrieval struggles on filings, tables, dates, and exact figures. On the 24 verified financial PDF test cases in [`testing/`](testing/), plain BGE-small vector search only hit `0.5937` MRR@10 and `70.8%` pass rate. Adding SQLite FTS5 BM25, RRF fusion, and a cross-encoder reranker (with table-pipe compaction and a 512-token window) pushed it to **`0.8729` MRR@10**, **`0.8328` Context Precision**, **`0.9167` exact-number anchor recall**, and **`91.7%` pass rate**.

At the same time, running the exact same cross-encoder ablation on 30,000 clean ArXiv abstracts taught an honest lesson: when FTS5 + BGE-small RRF already sits at **`0.9606` MRR@10 in `74.1 ms`**, an unblended web-trained MS MARCO reranker slightly drops ranking (`0.9349` MRR@10) and costs ~1.1 s on single-threaded CPU. So the UI and API let you toggle retrieval modes live (`dense`, `sparse`, `hybrid`, `hybrid_rerank`) and run a side-by-side **Compare Rerank** view on any query.

## Numbers at a glance

All metrics are reproducible locally with zero API keys. Full per-case tables live in [`testing/README.md`](testing/README.md) and raw JSON artifacts live in [`eval/`](eval/).

### Financial PDFs — before vs after reranking (`n=24`)

![Financial PDFs before vs after reranking](assets/rerank_ragas_finance.png)

| Pipeline | Page Hit@5 | MRR@10 | Context Precision | Context Recall (NLI) | Anchor Recall | Faithfulness (NLI) | Answer Relevancy | Pass Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense only (BGE-small) | 0.7917 | 0.5937 | 0.5741 | 0.4743 | 0.7500 | 1.0000 | 0.8146 | 0.7083 |
| Sparse only (FTS5 BM25) | 0.9167 | 0.8000 | 0.7462 | 0.5928 | 0.8854 | 0.9530 | 0.8119 | 0.8750 |
| Hybrid RRF (before rerank) | 0.9167 | 0.7514 | 0.7238 | 0.5559 | 0.8542 | 0.9627 | 0.8206 | 0.8333 |
| **Hybrid RRF + Rerank (after)** | **0.9583** | **0.8729** | **0.8328** | **0.5975** | **0.9167** | **0.9480** | **0.8172** | **0.9167** |

Adding cross-encoder reranking over Hybrid RRF lifted MRR@10 by **`+0.1215`**, Context Precision by **`+0.1090`**, Context Recall by **`+0.0416`**, Anchor Recall by **`+0.0625`**, and Pass Rate from `20/24` to **`22/24`**. On 23 of 24 cases the exact gold page landed in the top 5 (19 of 24 at rank #1).

*Note on NLI scoring:* `cross-encoder/nli-deberta-v3-small` is trained on prose sentences rather than pipe-delimited financial tables, so NLI Context Recall (`0.5975`) undercounts table hits where every exact dollar figure and date is present. That is why I also track **Anchor Recall** (`0.9167`) directly against verified numeric values and figure IDs.

### 30,000 ArXiv papers — retrieval ablation (`test n=200`)

![30,000 ArXiv papers retrieval ablation](assets/ablation_arxiv.png)

Hyperparameters (`rrf_k`, weights) and CRAG refusal thresholds were tuned on a separate 60-query validation split (`data/eval_val.json`) and evaluated on 200 untouched paraphrased queries (`data/eval_test.json`, stratified 50 each across `cs.CL`, `cs.AI`, `cs.LG`, `cs.CV`; mean query-title token overlap `0.202`, mean query-abstract overlap `0.621`).

| Pipeline | Hit@1 | Hit@5 | Recall@10 | MRR@10 | NDCG@10 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 `rank_bm25` (BM25Okapi) | 0.8900 | 0.9300 | 0.9650 | 0.9091 | 0.9222 | 125.8 | 185.0 |
| SQLite FTS5 BM25 | 0.9550 | 0.9800 | 0.9850 | 0.9642 | 0.9692 | 35.4 | 43.6 |
| BGE-small (fp32 FlatIP) | 0.8900 | 0.9500 | 0.9600 | 0.9123 | 0.9239 | 25.4 | 29.8 |
| BGE-small (SQ8, `11.52 MB`) | 0.8900 | 0.9500 | 0.9600 | 0.9128 | 0.9243 | 26.0 | 30.5 |
| Hybrid RRF (FTS5 + SQ8) | 0.9500 | 0.9750 | 0.9850 | 0.9606 | 0.9664 | 74.1 | 106.8 |
| Hybrid RRF + Rerank (uncached) | 0.9150 | 0.9650 | 0.9700 | 0.9349 | 0.9436 | 1117.0 | 1690.7 |
| Hybrid RRF + Rerank (warm cache) | 0.9150 | 0.9650 | 0.9700 | 0.9349 | 0.9436 | 658.6 | 787.9 |

Replacing Python `rank_bm25` with external-content SQLite FTS5 cut sparse p50 latency **`3.6x`** (`125.8 ms` → `35.4 ms`) and p95 **`4.2x`** (`185.0 ms` → `43.6 ms`) with zero startup tokenization.

### FAISS index compression (30,000 × 384-dim)

| Index Type | Disk | Compression | Build | Recall@10 vs Flat | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `flat` (fp32) | 46.08 MB | 1.00x | 0.01 s | 1.0000 | 1.963 | 2.429 |
| **`sq8` (shipped)** | **11.52 MB** | **4.00x** | **0.03 s** | **0.9905** | **2.716** | **2.890** |
| `hnsw_sq8` | 19.69 MB | 2.34x | 10.22 s | 0.9785 | 0.151 | 0.208 |
| `ivf_sq8` | 12.16 MB | 3.79x | 0.23 s | 0.9425 | 0.395 | 0.485 |
| `ivf_pq` | 2.47 MB | 18.67x | 8.89 s | 0.5880 | 0.105 | 0.118 |

`sq8` keeps `0.9905` recall@10 vs exact fp32 while shrinking the index `4.00x` (`46.08 MB` → `11.52 MB`).

### CRAG refusal & groundedness (untouched test split)

- **Refusal test set:** 200 in-domain ArXiv questions + 70 out-of-domain questions (35 everyday topics + 35 hard AI-adjacent questions about earnings, release dates, cloud pricing, CUDA debugging, and careers).
- **Threshold (`-1.4` cross-encoder logit, tuned on val):** Precision **`1.0000`**, Recall **`0.9429`** (`66/70` refused), F1 **`0.9706`**, Accuracy **`0.9852`**, ROC-AUC **`0.9999`**.
  - Easy OOD caught: `34/35` (`0.9714`, AUROC `1.0000`).
  - Hard AI-adjacent OOD caught: `32/35` (`0.9143`, AUROC `0.9997`).
  - In-domain false refusals: `0/200`.
- **Citations & NLI faithfulness (800 claims across 200 answers, zero-key extractive mode):** Gold citation hit rate **`0.9550`**, citation precision **`1.0000`**, mean sentence-level NLI entailment **`0.9690`** (`800/800` ≥ 0.5), contradiction rate **`0.0000`**.
- **Runtime footprint:** Cold start **`10.44 s`** (DB + FAISS + BGE-small + CrossEncoder), peak RSS **`552.2 MB`**, committed 30k artifacts **`41.14 MB`** (`29.61 MB` gzipped SQLite FTS5 + `11.52 MB` SQ8 FAISS).

## Architecture

```text
30,000 ArXiv abstracts (obswork/arxiv-ai-ml-100k-papers)     Financial PDFs (10-K, statements, Fed reports)
                     |                                                           |
                     v                                                           v
                 ingest.py                                    pdf_ingest.py (PyMuPDF find_tables +
                     |                                         caption/figure extraction + row repair)
                     +----------------------+------------------------------------+
                                            v
                    SQLite FTS5 (porter BM25, title boosted)  +  FAISS (SQ8 / FlatIP, BGE-small)
                                            |
                                            v
          User query -> FTS5 top-60 + Dense top-60 -> RRF -> Cross-encoder rerank (512 tok, pipe-compacted)
                                            |
                                            v
                   CRAG logit gate (accept / rewrite+retry / refuse) -> grounded answer + [citations]
                                            |
                                            v
                      FastAPI (/api/query, /compare, /stream, /ingest/pdf) + Web UI
```

## Quick start

### Local (FastAPI + Web UI)

```bash
git clone https://github.com/hrudai-1006/papermind-rag.git
cd papermind-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` for the UI and `http://127.0.0.1:8000/docs` for OpenAPI docs. On first boot, the split compressed database (`index/papers.db.gz.part00`–`part02`) reassembles and unpacks automatically to `index/papers.db`. No API key is required; the system runs out of the box with citation-linked extractive synthesis (keeping table rows intact with headers and units). Add `GROQ_API_KEY` or `HF_TOKEN` (or `OLLAMA_HOST`/`OLLAMA_MODEL`) in `.env` for generative streaming answers.

### Docker

```bash
cp .env.example .env   # optional: add GROQ_API_KEY
docker compose up --build
```

The Dockerfile uses a multi-stage `python:3.12-slim` build with CPU PyTorch wheels, runs as a non-root user, persists uploaded PDFs in a volume, and defines a `/api/health` healthcheck. *(Note: `docker` was not installed on the development machine used for this run, so container startup should be verified on a Docker-enabled host.)*

### Reproducing the indexes, tests, and benchmarks

```bash
# Unit and FastAPI integration tests
python -m pytest -v tests/

# Rebuild financial PDF index (downloads the 4 public PDFs into data/financial_pdfs/)
python scripts/download_financial_pdfs.py
python pdf_ingest.py

# Rebuild 30k ArXiv index (takes ~1-2 min on GPU, ~12 min on CPU/M4)
python ingest.py --limit 30000 --seed 42 --index-type sq8 --compress-db

# Re-run full benchmarks and regenerate testing/README.md + charts
python eval.py
python eval_ragas.py
python scripts/make_testing_report.py
python scripts/make_charts.py
```

## Repo layout

```text
api/                 FastAPI server (query, compare, SSE stream, live PDF upload, stats)
frontend/            Clean static web UI served by FastAPI (Search, Upload PDF, Benchmarks)
index/               Committed compact indexes (papers.db.gz, faiss.index, finance.db, finance.index)
data/                Stratified val/test eval splits and refusal benchmarks
eval/                Raw JSON outputs (results.json, finance_results.json, index_benchmark.json)
testing/             Human-readable test tables (README.md), financial_cases.json, CSV logs
tests/               Automated pytest unit and FastAPI TestClient suite
scripts/             Index benchmark, sharded embedder, eval builder, chart & report generators
config.py            Shared settings and environment overrides
db.py                SQLite external-content FTS5 store & safe query builder
pdf_ingest.py        Layout- and table-aware PDF parser (borderless 10-K tables + figure captions)
retriever.py         Dense + sparse retrieval, RRF fusion, cross-encoder reranking, stage traces
llm.py               Provider-agnostic generator (Groq -> HF Router -> Ollama -> extractive)
rag.py               CRAG pipeline (rewrite -> retrieve -> logit gate -> retry/refuse)
app.py               Streamlit entrypoint kept compatible with Streamlit Cloud
Dockerfile           Multi-stage production container image
docker-compose.yml   Single-command containerized launch
```

## Honest limitations & what I would do next

- **Abstracts vs full text on ArXiv:** Storing 30,000 full PDFs would take tens of gigabytes; only titles and abstracts are indexed for ArXiv. The full layout/table/figure parser runs on the financial PDF collection and live uploads.
- **No external LLM judge in local eval:** RAGAS-style metrics are computed locally with `cross-encoder/nli-deberta-v3-small` and `bge-small-en-v1.5` so anyone can reproduce them without API keys. Swapping in an LLM judge would score multi-column table entailment more accurately.
- **Score-blended reranking:** On 30k ArXiv abstracts, blending normalized RRF scores with cross-encoder logits (or switching to a domain-tuned reranker) should capture the best of both worlds.
- **Scanned image charts:** Chart extraction currently reads vector labels, captions, and source footnotes. Truly scanned PDFs or unlabeled plotted values would need OCR / a vision model.
- **Cross-encoder CPU latency:** Single-threaded CPU reranking of 32 passages at 512 tokens takes ~1.1 s p50; running ONNX INT8 quantization or batching on multi-core/GPU would bring this down sharply.

## Live demo (Streamlit Cloud)

https://papermind-rag-v8u2klen3mruvd9kbarwvh.streamlit.app/

## License

MIT

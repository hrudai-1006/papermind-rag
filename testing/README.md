# Test Results & Evaluation Tables

All numbers below are generated straight from reproducible local runs (`eval.py`, `eval_ragas.py`, `scripts/benchmark_indexes.py`). No API keys or hand-picked samples were used. RAGAS-compatible scores use `cross-encoder/nli-deberta-v3-small` entailment for Faithfulness and Context Recall, and `BAAI/bge-small-en-v1.5` cosine similarity for Answer Relevancy.

## 1. Financial PDFs — Before vs After Reranking

Evaluated on **24 test cases** across Apple FY24 Q4 Consolidated Financial Statements, NVIDIA FY25 Form 10-K, Federal Reserve Monetary Policy Report (June 2025), and Federal Reserve Financial Stability Report (November 2024).

| Retrieval Pipeline | Page Hit@5 | MRR@10 | Context Recall | Context Precision | Anchor Recall | Faithfulness | Answer Relevancy | Pass Rate | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sparse (FTS5 BM25) | 0.9167 | 0.8000 | 0.5928 | 0.7462 | 0.8854 | 0.9530 | 0.8119 | 0.8750 | 1.9 | 3.3 |
| Dense (BGE-small) | 0.7917 | 0.5937 | 0.4743 | 0.5741 | 0.7500 | 1.0000 | 0.8146 | 0.7083 | 11.3 | 46.2 |
| Hybrid RRF (before rerank) | 0.9167 | 0.7514 | 0.5559 | 0.7238 | 0.8542 | 0.9627 | 0.8206 | 0.8333 | 1.4 | 2.6 |
| **Hybrid RRF + Rerank (after)** | 0.9583 | 0.8729 | 0.5975 | 0.8328 | 0.9167 | 0.9480 | 0.8172 | 0.9167 | 1724.8 | 2838.4 |

Delta from adding cross-encoder reranking over Hybrid RRF: MRR@10 `+0.1215`, Context Recall `+0.0416`, Context Precision `+0.1090`, Faithfulness `-0.0147`, Pass Rate `+0.0834`.

### Per-Case Financial PDF Results

| ID | Doc | Type | Gold Page | Pre-Rerank Rank | Rerank Rank | Delta | Ctx Recall (pre -> post) | Faithfulness | Anchor Recall | Status | Latency (ms) |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: |
| FIN-01 | `apple_fy24_q4_statements` | table | p.1 | 1 | 1 | +0 | 1.00 -> 1.00 | 1.00 | 1.00 | PASS | 2598.8 |
| FIN-02 | `apple_fy24_q4_statements` | table | p.1 | 1 | 1 | +0 | 1.00 -> 1.00 | 1.00 | 1.00 | PASS | 1544.3 |
| FIN-03 | `apple_fy24_q4_statements` | table | p.2 | 1 | 1 | +0 | 1.00 -> 1.00 | 1.00 | 1.00 | PASS | 1712.5 |
| FIN-04 | `apple_fy24_q4_statements` | table | p.2 | 2 | 1 | +1 | 1.00 -> 1.00 | 1.00 | 1.00 | PASS | 2008.7 |
| FIN-05 | `apple_fy24_q4_statements` | table | p.3 | 2 | 1 | +1 | 0.02 -> 0.02 | 1.00 | 1.00 | PASS | 1328.3 |
| FIN-06 | `apple_fy24_q4_statements` | table | p.3 | 1 | 4 | -3 | 1.00 -> 1.00 | 0.05 | 1.00 | PASS | 3097.0 |
| FIN-07 | `nvidia_fy25_10k` | table | p.38,52 | 2 | 1 | +1 | 0.00 -> 0.00 | 1.00 | 0.00 | FAIL | 2056.2 |
| FIN-08 | `nvidia_fy25_10k` | table | p.38,52,65 | 1 | 1 | +0 | 1.00 -> 1.00 | 1.00 | 1.00 | PASS | 2239.8 |
| FIN-09 | `nvidia_fy25_10k` | table | p.80 | miss | miss | - | 0.00 -> 0.00 | 1.00 | 0.00 | FAIL | 1310.3 |
| FIN-10 | `nvidia_fy25_10k` | table | p.79 | 1 | 1 | +0 | 0.00 -> 0.00 | 1.00 | 1.00 | PASS | 1310.2 |
| FIN-11 | `nvidia_fy25_10k` | table | p.54 | 1 | 1 | +0 | 1.00 -> 1.00 | 0.70 | 1.00 | PASS | 2062.1 |
| FIN-12 | `nvidia_fy25_10k` | table | p.43,56 | 5 | 2 | +3 | 0.00 -> 0.00 | 1.00 | 1.00 | PASS | 1872.7 |
| FIN-13 | `nvidia_fy25_10k` | prose | p.6 | 1 | 1 | +0 | 0.00 -> 0.00 | 1.00 | 1.00 | PASS | 990.8 |
| FIN-14 | `fed_mpr_2025` | prose | p.11,15 | 1 | 1 | +0 | 0.01 -> 0.02 | 1.00 | 1.00 | PASS | 1683.3 |
| FIN-15 | `fed_mpr_2025` | prose | p.11,20 | 2 | 1 | +1 | 0.00 -> 0.00 | 1.00 | 1.00 | PASS | 1742.8 |
| FIN-16 | `fed_mpr_2025` | table | p.57 | 2 | 1 | +1 | 0.02 -> 1.00 | 1.00 | 1.00 | PASS | 2157.9 |
| FIN-17 | `fed_mpr_2025` | table | p.57 | miss | 5 | - | 0.28 -> 0.28 | 1.00 | 1.00 | PASS | 2880.7 |
| FIN-18 | `fed_mpr_2025` | figure | p.16 | 1 | 1 | +0 | 1.00 -> 1.00 | 1.00 | 1.00 | PASS | 1281.4 |
| FIN-19 | `fed_mpr_2025` | figure | p.60 | 1 | 1 | +0 | 1.00 -> 1.00 | 1.00 | 1.00 | PASS | 1699.5 |
| FIN-20 | `fed_fsr_2024` | table | p.14 | 1 | 1 | +0 | 1.00 -> 1.00 | 1.00 | 1.00 | PASS | 2011.5 |
| FIN-21 | `fed_fsr_2024` | table | p.24 | 1 | 1 | +0 | 1.00 -> 1.00 | 1.00 | 1.00 | PASS | 1713.2 |
| FIN-22 | `fed_fsr_2024` | prose | p.13 | 3 | 1 | +2 | 0.01 -> 0.01 | 1.00 | 1.00 | PASS | 1736.4 |
| FIN-23 | `fed_fsr_2024` | figure | p.14 | 1 | 1 | +0 | 1.00 -> 1.00 | 1.00 | 1.00 | PASS | 711.4 |
| FIN-24 | `fed_fsr_2024` | figure | p.19,20 | 1 | 1 | +0 | 1.00 -> 1.00 | 1.00 | 1.00 | PASS | 1106.5 |

## 2. 30,000 ArXiv Papers — Retrieval Ablation

Untouched test split: **200 paraphrased queries** (stratified across `cs.CL`, `cs.AI`, `cs.LG`, `cs.CV`; mean query-title token overlap `0.202`). Hyperparameters (`rrf_k`, weights) and CRAG thresholds were tuned strictly on the 60-query validation split.

| Pipeline | Hit@1 | Hit@5 | Recall@10 | Recall@20 | MRR@10 | NDCG@10 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 rank_bm25 (BM25Okapi) | 0.8900 | 0.9300 | 0.9650 | 0.9750 | 0.9091 | 0.9222 | 125.8 | 185.0 |
| SQLite FTS5 BM25 | 0.9550 | 0.9800 | 0.9850 | 0.9900 | 0.9642 | 0.9692 | 35.4 | 43.6 |
| BGE-small-en-v1.5 (FlatIP) | 0.8900 | 0.9500 | 0.9600 | 0.9600 | 0.9123 | 0.9239 | 25.4 | 29.8 |
| BGE-small-en-v1.5 (SQ8) | 0.8900 | 0.9500 | 0.9600 | 0.9600 | 0.9128 | 0.9243 | 26.0 | 30.5 |
| Hybrid RRF (default weights) | 0.9500 | 0.9750 | 0.9850 | 0.9850 | 0.9606 | 0.9664 | 74.1 | 106.8 |
| Hybrid RRF (val-tuned) | 0.9500 | 0.9700 | 0.9750 | 0.9750 | 0.9580 | 0.9621 | 72.2 | 103.3 |
| **Hybrid RRF + Rerank (uncached)** | 0.9150 | 0.9650 | 0.9700 | 0.9750 | 0.9349 | 0.9436 | 1117.0 | 1690.7 |
| Hybrid RRF + Rerank (warm cache) | 0.9150 | 0.9650 | 0.9700 | 0.9750 | 0.9349 | 0.9436 | 658.6 | 787.9 |

## 3. CRAG Refusal & Answer Groundedness (Test Split)

| Metric | Value |
| --- | --- |
| Refusal threshold (cross-encoder logit, tuned on val) | `-1.4` |
| Refusal Precision / Recall / F1 | `1.0` / `0.9429` / `0.9706` |
| Overall Refusal Accuracy | `0.9852` |
| ROC-AUC (all OOD vs in-domain) | `0.9999` |
| Easy OOD refused | `34/35` (0.971, AUROC `1.0`) |
| Hard AI-adjacent OOD refused | `32/35` (0.914, AUROC `0.9997`) |
| In-domain false refusals | `0/200` (0.000) |
| Gold citation hit rate (given answered) | `0.955` |
| Citation precision (cited IDs present in context) | `1.0` |
| NLI faithfulness mean entailment (800 claims) | `0.969` |
| NLI entailed rate (>= 0.5) | `1.0` |
| NLI contradiction rate (>= 0.5) | `0.0` |

### System Footprint (30,000 papers)

| Metric | Value |
| --- | --- |
| Cold start (DB + FAISS + BGE-small + CrossEncoder) | `10.44 s` |
| Peak RSS (evaluation process) | `1863.4 MB` |
| SQLite FTS5 DB (raw / gzipped) | `81.91 MB` / `29.61 MB` |
| FAISS index (`sq8`) | `11.52 MB` (`4.0x` vs fp32) |

## 4. FAISS Index Compression Benchmark (30,000 x 384-dim)

| Index Type | Disk (MB) | Compression | Build (s) | Recall@10 vs Flat | p50 (ms) | p95 (ms) | p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `flat` | 46.08 | 1.00x | 0.01 | 1.0000 | 1.963 | 2.429 | 2.761 |
| `sq8` | 11.52 | 4.00x | 0.03 | 0.9905 | 2.716 | 2.890 | 2.966 |
| `ivf_sq8` | 12.16 | 3.79x | 0.23 | 0.9425 | 0.395 | 0.485 | 0.518 |
| `hnsw_sq8` | 19.69 | 2.34x | 10.22 | 0.9785 | 0.151 | 0.208 | 0.239 |
| `ivf_pq` | 2.47 | 18.67x | 8.89 | 0.5880 | 0.105 | 0.118 | 0.132 |

## 5. Refusal & Out-of-Domain Test Cases

Full log in [`results_refusal.csv`](./results_refusal.csv) (70 cases). Showing sample rows across easy and hard AI-adjacent cases:

| Kind | Question | Max CE Logit | Decision | Expected | Status |
| --- | --- | ---: | --- | --- | --- |
| `easy_ood` | What is the best recipe for chocolate cake? | -9.579 | refuse | refuse | PASS |
| `easy_ood` | How do I fix a leaking kitchen faucet? | -9.913 | refuse | refuse | PASS |
| `easy_ood` | What are the symptoms of the common cold? | -9.401 | refuse | refuse | PASS |
| `easy_ood` | Who won the 2022 FIFA World Cup? | -0.738 | answer | refuse | FAIL |
| `easy_ood` | How do I change a flat car tire on the highway? | -7.135 | refuse | refuse | PASS |
| `easy_ood` | What is the capital of Australia? | -10.056 | refuse | refuse | PASS |
| `easy_ood` | How do I bake crusty sourdough bread at home? | -10.512 | refuse | refuse | PASS |
| `easy_ood` | What is the population of Tokyo right now? | -11.165 | refuse | refuse | PASS |
| `hard_ai_ood` | What was OpenAI's annual recurring revenue reported in late 2025? | -6.585 | refuse | refuse | PASS |
| `hard_ai_ood` | How much does an H100 GPU instance cost per hour on AWS right now? | -7.094 | refuse | refuse | PASS |
| `hard_ai_ood` | When will Anthropic release Claude 5 to the public? | -0.235 | answer | refuse | FAIL |
| `hard_ai_ood` | How do I resolve a pip dependency conflict between numpy 2 and torch on macOS? | -10.262 | refuse | refuse | PASS |
| `hard_ai_ood` | What is the best Coursera course to learn transformer architecture from scratch? | 0.063 | answer | refuse | FAIL |
| `hard_ai_ood` | How many employees currently work at Mistral AI in Paris? | -4.839 | refuse | refuse | PASS |
| `hard_ai_ood` | What is Meta's stock ticker symbol and current market cap? | -7.936 | refuse | refuse | PASS |
| `hard_ai_ood` | How do I configure nginx reverse proxy timeouts for my FastAPI LLM endpoint? | -6.933 | refuse | refuse | PASS |
| `hard_ai_ood` | Should I do a PhD in machine learning or join a startup after undergrad? | -1.586 | refuse | refuse | PASS |
| `hard_ai_ood` | What is the API rate limit for Groq's free developer tier today? | -10.034 | refuse | refuse | PASS |
| `hard_ai_ood` | How do I set up GitHub Actions secrets for my OpenAI API key? | -1.271 | answer | refuse | FAIL |
| `hard_ai_ood` | Which cloud provider offers the cheapest A100 spot instances in Europe? | -10.411 | refuse | refuse | PASS |

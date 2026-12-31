"""PaperMind - Polished Streamlit UI (hybrid RAG over 30k ArXiv papers & financial PDFs)."""
from __future__ import annotations

import html
import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st

import config as cfg
from llm import LLM
from rag import REFUSAL, RagPipeline
from retriever import Retriever

st.set_page_config(
    page_title="PaperMind — Hybrid RAG",
    page_icon=":material/description:",
    layout="wide",
    initial_sidebar_state="expanded",
)

STAGE_COLORS = {
    "embed_ms": "#0f4c81",
    "dense_ms": "#2563eb",
    "sparse_ms": "#0d9488",
    "rrf_ms": "#7c3aed",
    "fetch_ms": "#64748b",
    "rerank_ms": "#d97706",
    "generate_ms": "#16a34a",
}

STAGE_LABELS = {
    "embed_ms": "embed",
    "dense_ms": "dense",
    "sparse_ms": "fts5",
    "rrf_ms": "rrf",
    "fetch_ms": "fetch",
    "rerank_ms": "rerank",
    "generate_ms": "synth",
}

EXAMPLES = {
    "30K ArXiv": [
        "How does LoRA reduce GPU memory usage during fine-tuning of large language models?",
        "Compare retrieval-augmented generation methods that reduce hallucinations.",
        "How do diffusion models improve sample efficiency or inference speed?",
        "What methods make vision-language models better at spatial reasoning?",
    ],
    "Financial PDFs": [
        "What was NVIDIA's total revenue and gross profit for fiscal year 2025 compared to 2024?",
        "What were Apple's total net sales for Products and Services in the twelve months ended September 28, 2024?",
        "What did the Federal Reserve report for 12-month PCE inflation in April 2025?",
        "How did the November 2024 Financial Stability Report describe asset valuations and the yen-carry trade?",
    ],
}

CUSTOM_CSS = """
<style>
  :root {
    --pm-bg: #f7f6f2;
    --pm-surface: #ffffff;
    --pm-muted: #f1efe9;
    --pm-border: #e2dfd7;
    --pm-ink: #17171a;
    --pm-ink-muted: #57554f;
    --pm-accent: #0f4c81;
    --pm-accent-soft: #e8f0f8;
    --pm-good: #166534;
    --pm-good-soft: #e6f4ea;
    --pm-warn: #92400e;
    --pm-warn-soft: #fef3c7;
    --pm-bad: #991b1b;
    --pm-bad-soft: #fee2e2;
  }

  .stApp {
    background-color: var(--pm-bg);
    color: var(--pm-ink);
  }
  .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
    color: var(--pm-ink);
  }
  .stApp [data-testid="stCaptionContainer"] p {
    color: var(--pm-ink-muted);
  }

  section[data-testid="stSidebar"] {
    background-color: var(--pm-surface);
    border-right: 1px solid var(--pm-border);
  }

  .block-container {
    max-width: 1120px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
  }

  #MainMenu, footer { visibility: hidden; }
  header[data-testid="stHeader"] {
    background: rgba(247, 246, 242, 0.85);
    backdrop-filter: blur(8px);
  }

  /* Masthead */
  .pm-masthead {
    background: var(--pm-surface);
    border: 1px solid var(--pm-border);
    border-radius: 10px;
    padding: 18px 22px;
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }
  .pm-brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .pm-mark {
    width: 38px;
    height: 38px;
    border-radius: 7px;
    background: var(--pm-ink);
    color: #ffffff;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.04em;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }
  .pm-title {
    margin: 0;
    font-size: 20px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--pm-ink);
    line-height: 1.2;
  }
  .pm-sub {
    margin: 2px 0 0;
    font-size: 12.5px;
    color: var(--pm-ink-muted);
  }
  .pm-pills {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
  }
  .pm-pill {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    font-weight: 500;
    padding: 4px 10px;
    border-radius: 999px;
    background: var(--pm-muted);
    border: 1px solid var(--pm-border);
    color: var(--pm-ink-muted);
  }
  .pm-pill-live {
    background: var(--pm-good-soft);
    border-color: #bbf7d0;
    color: var(--pm-good);
  }

  /* Badges */
  .pm-meta-row {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 8px;
    font-size: 12px;
    color: var(--pm-ink-muted);
  }
  .pm-badge {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 4px;
    display: inline-block;
  }
  .pm-badge-good { background: var(--pm-good-soft); color: var(--pm-good); }
  .pm-badge-warn { background: var(--pm-warn-soft); color: var(--pm-warn); }
  .pm-badge-bad { background: var(--pm-bad-soft); color: var(--pm-bad); }
  .pm-badge-blue { background: var(--pm-accent-soft); color: var(--pm-accent); }
  .pm-badge-neutral { background: var(--pm-muted); color: var(--pm-ink-muted); }

  /* Trace bar */
  .pm-trace-box {
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid var(--pm-border);
  }
  .pm-trace-head {
    display: flex;
    justify-content: space-between;
    font-size: 11.5px;
    color: var(--pm-ink-muted);
    margin-bottom: 5px;
  }
  .pm-trace-bar {
    display: flex;
    height: 7px;
    border-radius: 4px;
    overflow: hidden;
    background: var(--pm-muted);
  }
  .pm-trace-legend {
    margin-top: 6px;
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 10.5px;
    color: var(--pm-ink-muted);
  }
  .pm-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 2px;
    margin-right: 4px;
    vertical-align: middle;
  }

  /* Source cards */
  .pm-source-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
    margin-bottom: 6px;
  }
  .pm-source-title {
    font-size: 14px;
    font-weight: 600;
    color: var(--pm-ink);
    text-decoration: none;
    line-height: 1.35;
  }
  .pm-source-title:hover {
    color: var(--pm-accent);
    text-decoration: underline;
  }
  .pm-score {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11.5px;
    color: var(--pm-ink-muted);
    white-space: nowrap;
  }

  /* Welcome card */
  .pm-empty {
    background: var(--pm-surface);
    border: 1px solid var(--pm-border);
    border-radius: 10px;
    padding: 20px 22px;
    margin: 8px 0 12px;
  }
  .pm-empty h3 {
    margin: 0 0 4px;
    font-size: 15px;
    font-weight: 600;
    color: var(--pm-ink);
  }
  .pm-empty p {
    margin: 0;
    font-size: 13px;
    color: var(--pm-ink-muted);
  }

  /* KPI cards */
  .pm-kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 10px;
    margin: 8px 0 18px;
  }
  .pm-kpi {
    background: var(--pm-surface);
    border: 1px solid var(--pm-border);
    border-radius: 8px;
    padding: 14px 16px;
  }
  .pm-kpi-label {
    font-size: 11.5px;
    color: var(--pm-ink-muted);
    font-weight: 500;
  }
  .pm-kpi-val {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 21px;
    font-weight: 700;
    color: var(--pm-ink);
    margin: 3px 0 2px;
  }
  .pm-kpi-sub {
    font-size: 11px;
    color: var(--pm-ink-muted);
  }

  /* Buttons & tabs polish */
  .stButton > button {
    border-radius: 7px;
    border: 1px solid var(--pm-border);
    background: var(--pm-surface);
    color: var(--pm-ink);
    font-size: 12.5px;
    font-weight: 500;
    text-align: left;
    transition: border-color 0.15s ease, background-color 0.15s ease;
  }
  .stButton > button:hover {
    border-color: var(--pm-accent);
    background: var(--pm-accent-soft);
    color: var(--pm-accent);
  }
  button[kind="primary"] {
    background: var(--pm-accent) !important;
    border-color: var(--pm-accent) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
  }
  button[kind="primary"]:hover {
    background: #0b3a63 !important;
  }

  /* Chat bubbles framed cleanly */
  div[data-testid="stChatMessage"] {
    background: var(--pm-surface);
    border: 1px solid var(--pm-border);
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 10px;
  }

  /* Tabs bar */
  button[data-baseweb="tab"] {
    font-size: 13.5px;
    font-weight: 600;
    color: var(--pm-ink-muted);
  }
  button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--pm-accent);
  }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _esc(val) -> str:
    return html.escape("" if val is None else str(val))


def _load_json(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


@st.cache_resource(show_spinner="Loading indexes and retrieval models...")
def get_pipelines() -> dict[str, RagPipeline]:
    pipes: dict[str, RagPipeline] = {}
    ax = Retriever(db_path=cfg.PAPERS_DB, gz_path=cfg.PAPERS_DB_GZ, index_path=cfg.FAISS_INDEX)
    llm = LLM(encode_fn=ax.encode_texts)
    pipes["30K ArXiv"] = RagPipeline(ax, llm)
    if cfg.FINANCE_DB.exists() and cfg.FINANCE_INDEX.exists():
        fin = Retriever(db_path=cfg.FINANCE_DB, index_path=cfg.FINANCE_INDEX, load_embedder=False)
        fin.embedder = ax.embedder
        fin.reranker = ax._ensure_reranker()
        pipes["Financial PDFs"] = RagPipeline(fin, llm)
    return pipes


def _decision_badge_html(decision: str, refused: bool) -> str:
    if refused:
        cls = "pm-badge-bad"
    elif "rewrite" in decision or "rewritten" in decision or "llm_" in decision:
        cls = "pm-badge-warn"
    else:
        cls = "pm-badge-good"
    return f'<span class="pm-badge {cls}">{_esc(decision)}</span>'


def _type_badge_html(cat: str) -> str:
    mapping = {
        "table": "pm-badge-blue",
        "figure": "pm-badge-warn",
        "prose": "pm-badge-neutral",
    }
    cls = mapping.get(cat, "pm-badge-neutral")
    return f'<span class="pm-badge {cls}">{_esc(cat or "doc")}</span>'


def _render_trace_html(trace: dict) -> str:
    keys = [k for k in STAGE_COLORS if float(trace.get(k) or 0) > 0]
    total = sum(float(trace.get(k) or 0) for k in keys) or 1.0
    segs = "".join(
        f'<div style="width:{max(float(trace[k]) / total * 100, 2.0):.2f}%;background:{STAGE_COLORS[k]};height:100%" '
        f'title="{STAGE_LABELS[k]}: {float(trace[k]):.1f} ms"></div>'
        for k in keys
    )
    legend = "".join(
        f'<span><span class="pm-dot" style="background:{STAGE_COLORS[k]}"></span>'
        f'{STAGE_LABELS[k]} {float(trace[k]):.1f}ms</span>'
        for k in keys
    )
    ret_ms = trace.get("total_ms", 0)
    all_ms = trace.get("pipeline_total_ms", ret_ms)
    cache_tag = " &middot; cache hit" if trace.get("cache_hit") else ""
    return (
        f'<div class="pm-trace-box">'
        f'<div class="pm-trace-head">'
        f'<span>Stage latency breakdown</span>'
        f'<span style="font-family:ui-monospace,monospace">retrieval {ret_ms} ms | total {all_ms} ms{cache_tag}</span>'
        f'</div>'
        f'<div class="pm-trace-bar">{segs}</div>'
        f'<div class="pm-trace-legend">{legend}</div>'
        f'</div>'
    )


def _render_source_card(src: dict, rank: int, score: float, prev_rank: int | None = None, show_delta: bool = False) -> None:
    aid = src.get("arxiv_id", "")
    title = src.get("title", "")
    url = src.get("pdf_url", "")
    cat = src.get("primary_category", "")
    yr = src.get("year", "")
    body = src.get("abstract") or src.get("text", "")

    delta_html = ""
    if show_delta:
        if prev_rank is None:
            delta_html = '<span class="pm-badge pm-badge-good">new from pool</span>'
        elif prev_rank > rank:
            delta_html = f'<span class="pm-badge pm-badge-good">&uarr; +{prev_rank - rank} (was #{prev_rank})</span>'
        elif prev_rank < rank:
            delta_html = f'<span class="pm-badge pm-badge-bad">&darr; {prev_rank - rank} (was #{prev_rank})</span>'
        else:
            delta_html = f'<span class="pm-badge pm-badge-neutral">= #{prev_rank}</span>'

    title_html = (
        f'<a class="pm-source-title" href="{_esc(url)}" target="_blank" rel="noopener">#{rank} &middot; {_esc(title)}</a>'
        if url
        else f'<span class="pm-source-title">#{rank} &middot; {_esc(title)}</span>'
    )
    with st.container(border=True):
        st.markdown(
            f'<div class="pm-source-head">{title_html}'
            f'<span class="pm-score">{score:+.3f}</span></div>'
            f'<div class="pm-meta-row">'
            f'<span style="font-family:ui-monospace,monospace">{_esc(aid)}</span>'
            f'{_type_badge_html(cat)}'
            f'<span>{_esc(yr)}</span>'
            f'{delta_html}'
            f'</div>',
            unsafe_allow_html=True,
        )
        # Render Markdown tables natively inside the card, trim very long prose cleanly.
        if cat == "table":
            st.markdown(body)
        else:
            preview = body if len(body) <= 700 else body[:700].rstrip() + "..."
            st.caption(preview)


def _format_answer_with_links(answer: str, chunks: list[dict]) -> str:
    by_id = {c["arxiv_id"]: c.get("pdf_url", "") for c in chunks}
    out = answer
    for aid, url in by_id.items():
        if url and f"[{aid}]" in out:
            out = out.replace(f"[{aid}]", f"[[{aid}]]({url})")
    return out


# ── Load shared pipelines ──────────────────────────────────────────────────────
pipelines = get_pipelines()
ax_pipe = pipelines.get("30K ArXiv")
fin_pipe = pipelines.get("Financial PDFs")
llm_mode = (ax_pipe or fin_pipe).llm.mode if (ax_pipe or fin_pipe) else "offline"
llm_pill_cls = "pm-pill pm-pill-live" if llm_mode in ("groq", "hf", "ollama") else "pm-pill"
ax_count = f"{ax_pipe.retriever.num_docs():,}" if ax_pipe else "offline"
fin_count = f"{fin_pipe.retriever.num_docs():,}" if fin_pipe else "offline"

# ── Masthead ───────────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <div class="pm-masthead">
      <div class="pm-brand">
        <div class="pm-mark">PM</div>
        <div>
          <h1 class="pm-title">PaperMind</h1>
          <p class="pm-sub">Hybrid dense + sparse retrieval with cross-encoder reranking &amp; grounded citations</p>
        </div>
      </div>
      <div class="pm-pills">
        <span class="pm-pill">ArXiv: {_esc(ax_count)}</span>
        <span class="pm-pill">Finance: {_esc(fin_count)} chunks</span>
        <span class="{llm_pill_cls}">LLM: {_esc(llm_mode)}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar controls ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Controls")
    collection = st.radio(
        "Collection",
        list(pipelines.keys()),
        index=0,
        horizontal=False,
    )
    active_pipe = pipelines[collection]
    mode_labels = {
        "hybrid_rerank": "Hybrid RRF + Rerank",
        "hybrid": "Hybrid RRF (fast, no rerank)",
        "dense": "Dense only (BGE-small)",
        "sparse": "Sparse only (FTS5 BM25)",
    }
    default_mode_idx = 1 if collection == "30K ArXiv" else 0
    mode_key = st.selectbox(
        "Retrieval mode",
        list(mode_labels.keys()),
        index=default_mode_idx,
        format_func=lambda k: mode_labels[k],
    )
    top_k = st.slider("Candidate pool (top-K)", 12, 48, cfg.FUSED_TOP_K, step=4)

    cat_counts = active_pipe.retriever.category_counts()
    sel_cats = st.multiselect(
        "Category / chunk filter",
        options=list(cat_counts.keys()),
        default=[],
        help="Optional SQL filter applied before dense + sparse retrieval.",
    )
    yr_min, yr_max = active_pipe.retriever.year_range()
    if yr_max > yr_min:
        yr_range = st.slider("Year range", yr_min, yr_max, (yr_min, yr_max))
    else:
        yr_range = (yr_min, yr_max)

    st.divider()
    show_sources = st.toggle("Show sources", value=True)
    expand_sources = st.toggle("Expand latest sources", value=True)
    show_trace = st.toggle("Show latency breakdown", value=True)

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption(
        f"**Embedder:** `{cfg.EMBED_MODEL.split('/')[-1]}`  \n"
        f"**Reranker:** `{cfg.RERANK_MODEL.split('/')[-1]}`  \n"
        f"**Sparse:** SQLite FTS5 (BM25)  \n"
        f"**LLM:** `{llm_mode}`"
        + (f" (`{cfg.GROQ_MODEL}`)" if llm_mode == "groq" else "")
    )
    if llm_mode == "extractive":
        st.caption("Running in zero-key extractive mode. Add `GROQ_API_KEY` in Secrets for synthesized comparisons.")

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab_chat, tab_compare, tab_bench = st.tabs(["Search & Chat", "Compare Rerank", "Benchmarks"])

with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if not st.session_state.messages:
        desc = (
            "Search 30,000 ArXiv papers across cs.AI, cs.LG, cs.CV, cs.CL, and stat.ML (2022–2025). "
            "Hybrid RRF hits 0.9606 MRR@10 at ~74 ms p50; switch to reranking in the sidebar for cross-encoder scoring."
            if collection == "30K ArXiv"
            else "Query 284 pages of Apple FY24 statements, NVIDIA FY25 Form 10-K, Fed MPR June 2025, and Fed FSR Nov 2024 — "
            "including structured Markdown tables and extracted chart captions."
        )
        st.markdown(
            f'<div class="pm-empty"><h3>Ask about {_esc(collection)}</h3><p>{_esc(desc)}</p></div>',
            unsafe_allow_html=True,
        )
        ex_list = EXAMPLES.get(collection, [])
        cols = st.columns(2)
        for i, q in enumerate(ex_list):
            if cols[i % 2].button(q, key=f"ex_{collection}_{i}", use_container_width=True):
                st.session_state["prefill"] = q

    for idx, m in enumerate(st.session_state.messages):
        with st.chat_message(m["role"]):
            if m["role"] == "assistant" and m.get("decision"):
                rw = f'<span>rewritten &rarr; <code>{_esc(m["query_used"])}</code></span>' if m.get("rewritten") else f'<span>mode: <code>{_esc(m.get("mode", ""))}</code></span>'
                tot = m.get("trace", {}).get("pipeline_total_ms", m.get("trace", {}).get("total_ms", 0))
                st.markdown(
                    f'<div class="pm-meta-row">'
                    f'{_decision_badge_html(m["decision"], m.get("refused", False))}'
                    f'{rw}'
                    f'<span style="font-family:ui-monospace,monospace">{tot} ms</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            st.markdown(m["display_content"])
            if m["role"] == "assistant" and show_trace and m.get("trace"):
                st.markdown(_render_trace_html(m["trace"]), unsafe_allow_html=True)
            if m["role"] == "assistant" and show_sources and m.get("sources"):
                is_latest = idx == len(st.session_state.messages) - 1
                with st.expander(
                    f"Sources ({len(m['sources'])} passages)",
                    expanded=(expand_sources and is_latest),
                ):
                    for r_i, (src, sc) in enumerate(zip(m["sources"], m.get("scores", [])), start=1):
                        _render_source_card(src, r_i, sc)

    prefill = st.session_state.pop("prefill", None)
    prompt = st.chat_input(f"Ask a question over {collection}...") or prefill

    if prompt:
        history = [
            {"role": m["role"], "content": m["raw_content"]}
            for m in st.session_state.messages
        ]
        st.session_state.messages.append({
            "role": "user",
            "raw_content": prompt,
            "display_content": prompt,
        })
        with st.chat_message("user"):
            st.markdown(prompt)

        rel_thr = cfg.RELEVANCE_THRESHOLD if collection == "30K ArXiv" else min(cfg.RELEVANCE_THRESHOLD, -2.5)
        low_thr = cfg.AMBIGUOUS_LOW if collection == "30K ArXiv" else min(cfg.AMBIGUOUS_LOW, -4.0)
        high_thr = cfg.AMBIGUOUS_HIGH if collection == "30K ArXiv" else 0.5
        effective_rerank = mode_key == "hybrid_rerank"

        with st.chat_message("assistant"):
            t0 = time.perf_counter()
            with st.spinner("Retrieving passages..."):
                chunks, scores, q_used, rewritten, refused, decision, trace = active_pipe.decide(
                    prompt,
                    history=history,
                    top_k=top_k,
                    rerank=effective_rerank,
                    mode=mode_key,
                    categories=(sel_cats or None),
                    year_min=yr_range[0],
                    year_max=yr_range[1],
                    low_threshold=low_thr,
                    high_threshold=high_thr,
                    rel_threshold=rel_thr,
                    allow_retry=(collection == "30K ArXiv"),
                )

            rw_html = f'<span>rewritten &rarr; <code>{_esc(q_used)}</code></span>' if rewritten else f'<span>mode: <code>{_esc(mode_key)}</code></span>'
            meta_placeholder = st.empty()
            meta_placeholder.markdown(
                f'<div class="pm-meta-row">{_decision_badge_html(decision, refused)}{rw_html}</div>',
                unsafe_allow_html=True,
            )

            t_gen = time.perf_counter()
            if refused:
                raw_answer = REFUSAL if collection == "30K ArXiv" else (
                    "No strong match found in the indexed financial filings. "
                    "Try specifying an issuer, metric, year, or table/figure label."
                )
                st.markdown(raw_answer)
            elif active_pipe.llm.mode == "groq":
                streamed = st.write_stream(active_pipe.llm.stream(prompt, chunks))
                raw_answer = str(streamed or "").strip()
            else:
                raw_answer = active_pipe.llm.generate(prompt, chunks)
                st.markdown(_format_answer_with_links(raw_answer, chunks))

            gen_ms = round((time.perf_counter() - t_gen) * 1000, 1)
            total_ms = round((time.perf_counter() - t0) * 1000, 1)
            trace_dict = trace.as_dict()
            trace_dict["generate_ms"] = gen_ms
            trace_dict["pipeline_total_ms"] = total_ms

            meta_placeholder.markdown(
                f'<div class="pm-meta-row">'
                f'{_decision_badge_html(decision, refused)}'
                f'{rw_html}'
                f'<span style="font-family:ui-monospace,monospace">{total_ms} ms</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            if show_trace:
                st.markdown(_render_trace_html(trace_dict), unsafe_allow_html=True)

            display_answer = raw_answer if refused else _format_answer_with_links(raw_answer, chunks)
            if show_sources and chunks:
                with st.expander(f"Sources ({len(chunks)} passages)", expanded=expand_sources):
                    for r_i, (src, sc) in enumerate(zip(chunks, scores), start=1):
                        _render_source_card(src, r_i, sc)

        st.session_state.messages.append({
            "role": "assistant",
            "raw_content": raw_answer,
            "display_content": display_answer,
            "sources": chunks,
            "scores": scores,
            "decision": decision,
            "refused": refused,
            "rewritten": rewritten,
            "query_used": q_used,
            "mode": mode_key,
            "trace": trace_dict,
        })

with tab_compare:
    st.markdown(
        '<div class="pm-empty">'
        '<h3>Before vs After Cross-Encoder Reranking</h3>'
        '<p>Run the same query through Hybrid RRF (before) and ms-marco-MiniLM-L-6-v2 reranking (after) side by side to inspect exact rank flips and latency cost.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    cmp_col_sel = st.selectbox(
        "Collection to compare",
        list(pipelines.keys()),
        index=(1 if "Financial PDFs" in pipelines else 0),
        key="cmp_collection",
    )
    default_cmp_q = (
        "What was NVIDIA's total revenue and gross profit for fiscal year 2025 compared to 2024?"
        if cmp_col_sel == "Financial PDFs"
        else "How does LoRA reduce GPU memory usage during fine-tuning of large language models?"
    )
    cmp_q = st.text_input("Query", value=default_cmp_q, key="cmp_query")
    if st.button("Compare Rerank", type="primary"):
        cp = pipelines[cmp_col_sel]
        with st.spinner("Running Hybrid RRF and Cross-Encoder Rerank..."):
            b_chunks, b_scores, b_trace = cp.retriever.retrieve_full(
                cmp_q, top_k=top_k, rerank=False, mode="hybrid"
            )
            a_chunks, a_scores, a_trace = cp.retriever.retrieve_full(
                cmp_q, top_k=top_k, rerank=True, mode="hybrid_rerank"
            )
        prev_map = {c["arxiv_id"]: i + 1 for i, c in enumerate(b_chunks)}
        left, right = st.columns(2)
        with left:
            st.markdown(f"**Before: Hybrid RRF** &nbsp; `{b_trace.total_ms:.1f} ms`")
            for i, (src, sc) in enumerate(zip(b_chunks, b_scores), start=1):
                _render_source_card(src, i, sc)
        with right:
            st.markdown(f"**After: Cross-Encoder Rerank** &nbsp; `{a_trace.total_ms:.1f} ms`")
            for i, (src, sc) in enumerate(zip(a_chunks, a_scores), start=1):
                _render_source_card(src, i, sc, prev_rank=prev_map.get(src["arxiv_id"]), show_delta=True)

with tab_bench:
    ax_res = _load_json(cfg.RESULTS_JSON)
    fin_res = _load_json(cfg.FINANCE_RESULTS_JSON)
    idx_res = _load_json(cfg.EVAL_DIR / "index_benchmark.json")

    if isinstance(ax_res, dict):
        hyb = ax_res.get("ablations_test", {}).get("hybrid_rrf_sq8_default", {})
        rr = ax_res.get("ablations_test", {}).get("hybrid_rrf_rerank_sq8", {})
        ref = ax_res.get("refusal_test", {})
        fin_rr = fin_res.get("summary", {}).get("hybrid_rerank", {}) if isinstance(fin_res, dict) else {}
        fin_hyb = fin_res.get("summary", {}).get("hybrid", {}) if isinstance(fin_res, dict) else {}

        st.markdown(
            f"""
            <div class="pm-kpi-grid">
              <div class="pm-kpi">
                <div class="pm-kpi-label">ArXiv Corpus</div>
                <div class="pm-kpi-val">{ax_res.get('manifest', {}).get('corpus_size', 0):,}</div>
                <div class="pm-kpi-sub">cs.AI, cs.LG, cs.CV, cs.CL, stat.ML</div>
              </div>
              <div class="pm-kpi">
                <div class="pm-kpi-label">ArXiv Hybrid MRR@10</div>
                <div class="pm-kpi-val">{hyb.get('mrr@10', 0):.4f}</div>
                <div class="pm-kpi-sub">reranked: {rr.get('mrr@10', 0):.4f} &middot; p50 {hyb.get('p50_ms', '-')} ms</div>
              </div>
              <div class="pm-kpi">
                <div class="pm-kpi-label">Finance Rerank MRR@10</div>
                <div class="pm-kpi-val">{fin_rr.get('mrr_at_10', 0):.4f}</div>
                <div class="pm-kpi-sub">up from {fin_hyb.get('mrr_at_10', 0):.4f} pre-rerank</div>
              </div>
              <div class="pm-kpi">
                <div class="pm-kpi-label">CRAG Refusal F1</div>
                <div class="pm-kpi-val">{ref.get('refusal_f1', 0):.4f}</div>
                <div class="pm-kpi-sub">AUROC {ref.get('auroc', 0):.4f} &middot; {ref.get('in_domain_false_refusal_rate', 0):.0%} false refusals</div>
              </div>
              <div class="pm-kpi">
                <div class="pm-kpi-label">FAISS SQ8 Size</div>
                <div class="pm-kpi-val">{ax_res.get('system', {}).get('faiss_mb', '-')} MB</div>
                <div class="pm-kpi-sub">{ax_res.get('manifest', {}).get('compression_ratio', '-')}x smaller than fp32</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c1, c2 = st.columns(2)
    fin_chart = cfg.ASSETS_DIR / "rerank_ragas_finance.png"
    ax_chart = cfg.ASSETS_DIR / "ablation_arxiv.png"
    if fin_chart.exists():
        c1.image(str(fin_chart), use_container_width=True)
    if ax_chart.exists():
        c2.image(str(ax_chart), use_container_width=True)

    if isinstance(fin_res, dict) and fin_res.get("summary"):
        st.markdown("#### Financial PDFs — Before vs After Reranking (n=24)")
        rows = [
            {
                "Pipeline": k,
                "Page Hit@5": v["page_hit_at_5"],
                "MRR@10": v["mrr_at_10"],
                "Ctx Prec.": v["context_precision"],
                "Ctx Recall (NLI)": v["context_recall"],
                "Anchor Recall": v["anchor_recall"],
                "Faithfulness (NLI)": v["faithfulness"],
                "Pass Rate": v["pass_rate"],
                "p50 (ms)": v["p50_ms"],
            }
            for k, v in fin_res["summary"].items()
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    if isinstance(ax_res, dict) and ax_res.get("ablations_test"):
        st.markdown("#### 30K ArXiv Papers — Retrieval Ablation (test n=200)")
        rows = [
            {
                "Pipeline": k,
                "Hit@1": v["hit@1"],
                "Hit@5": v["hit@5"],
                "Recall@10": v["recall@10"],
                "MRR@10": v["mrr@10"],
                "NDCG@10": v["ndcg@10"],
                "p50 (ms)": v["p50_ms"],
                "p95 (ms)": v["p95_ms"],
            }
            for k, v in ax_res["ablations_test"].items()
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    if isinstance(idx_res, list):
        st.markdown("#### FAISS Index Compression Benchmark (30,000 x 384-dim)")
        st.dataframe(pd.DataFrame(idx_res), hide_index=True, use_container_width=True)

"""PaperMind - Streamlit UI (kept compatible with Streamlit Cloud deployment)."""
from __future__ import annotations

import streamlit as st

import config as cfg
from llm import LLM
from rag import RagPipeline
from retriever import Retriever

st.set_page_config(page_title="PaperMind - Hybrid RAG", layout="wide")

st.title("PaperMind")
st.caption(
    "Hybrid RAG over 30,000 ArXiv AI/ML papers and complex financial PDFs "
    "(SQLite FTS5 BM25 + FAISS SQ8 + RRF + cross-encoder reranking + CRAG gating)."
)


@st.cache_resource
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


pipelines = get_pipelines()

with st.sidebar:
    st.subheader("Settings")
    col_name = st.selectbox("Collection", list(pipelines.keys()))
    pipeline = pipelines[col_name]
    st.write(f"LLM mode: `{pipeline.llm.mode}`")
    st.write(f"Index size: `{pipeline.retriever.num_docs():,}` chunks")
    mode = st.selectbox("Retrieval mode", ["hybrid_rerank", "hybrid", "dense", "sparse"], index=0)
    top_k = st.slider("Candidate pool (top-K)", 10, 40, cfg.FUSED_TOP_K)
    show_sources = st.toggle("Show sources", value=True)
    show_debug = st.toggle("Show trace JSON", value=False)
    st.divider()
    examples = (
        [
            "How does LoRA reduce GPU memory usage during fine-tuning?",
            "Compare retrieval-augmented generation methods that reduce hallucinations.",
            "How do diffusion models speed up image synthesis?",
        ]
        if col_name == "30K ArXiv"
        else [
            "What was NVIDIA's total revenue and gross profit in FY2025 vs FY2024?",
            "What were Apple's Products and Services net sales in FY2024?",
            "What was 12-month PCE inflation in April 2025 according to the Fed?",
        ]
    )
    st.markdown("**Example questions**")
    for e in examples:
        if st.button(e, use_container_width=True):
            st.session_state["prefill"] = e

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources") and show_sources:
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.markdown(f"- `[{s['arxiv_id']}]` [{s['title']}]({s['pdf_url']})")
        if m.get("debug") and show_debug:
            st.json(m["debug"])

prefill = st.session_state.pop("prefill", None)
prompt = st.chat_input("Ask a question...") or prefill

if prompt:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving and reranking..."):
            res = pipeline.run(
                prompt,
                history=history,
                top_k=top_k,
                rerank=(mode == "hybrid_rerank"),
                mode=mode,
            )
        st.markdown(res.answer)
        if show_sources and res.chunks:
            with st.expander("Sources"):
                for c, sc in zip(res.chunks, res.scores):
                    st.markdown(f"- `{sc:+.3f}` `[{c['arxiv_id']}]` [{c['title']}]({c['pdf_url']})")
        if show_debug:
            st.json({"decision": res.decision, "rewritten": res.rewritten, "query_used": res.query_used, **res.trace})
    st.session_state.messages.append({
        "role": "assistant",
        "content": res.answer,
        "sources": res.chunks,
        "debug": {"decision": res.decision, **res.trace},
    })

"""Corrective RAG (CRAG) pipeline with score gating, query rewriting, and citations."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Iterable

import config as cfg
from llm import LLM, validate_citations
from retriever import RetrievalTrace, Retriever

REFUSAL = (
    "I couldn't find strong enough evidence in the 30,000 indexed ArXiv papers to answer "
    "that confidently. Try rephrasing with technical terms, widening the category/year "
    "filters, or asking about ML, AI, NLP, CV, or statistical learning research."
)

_QUESTION_PREFIXES = re.compile(
    r"^(?:can you |could you |please |tell me |explain |describe |what is |what are |"
    r"how does |how do |how can |why does |why do |which |is there )+",
    re.IGNORECASE,
)


@dataclass
class RagResult:
    answer: str
    chunks: list[dict]
    scores: list[float]
    query_used: str
    original_query: str
    rewritten: bool = False
    refused: bool = False
    decision: str = "accepted"
    citations: dict = field(default_factory=dict)
    trace: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


def heuristic_rewrite(question: str) -> str:
    """Strip conversational lead-ins to produce a tighter keyword-style search query."""
    cleaned = _QUESTION_PREFIXES.sub("", question.strip()).rstrip("?.! ").strip()
    return cleaned if len(cleaned) >= 10 else question.strip()


_FOLLOWUP_PATTERNS = re.compile(
    r"(?:^(?:and|also|plus|what about|how about|why does (?:it|this|that)|how does (?:it|this|that)|"
    r"compare (?:it|them|these|those)|tell me more|elaborate|give an example)\b|"
    r"\b(?:it|its|they|their|them)\b|"
    r"\b(?:this|that|these|those)\s+(?:paper|method|model|approach|technique|framework|result|metric|table|figure)s?\b)",
    re.IGNORECASE,
)


def carry_context_query(question: str, history: list[dict]) -> str:
    """Lightweight zero-key follow-up expansion only for genuine back-references."""
    if not history:
        return question
    q = question.strip()
    is_short = len(q.split()) <= 5
    if not is_short and not _FOLLOWUP_PATTERNS.search(q):
        return q
    last_user = next((m["content"] for m in reversed(history) if m.get("role") == "user"), "")
    if not last_user:
        return q
    return f"{heuristic_rewrite(last_user)} {q}".strip()


class RagPipeline:
    def __init__(self, retriever: Retriever, llm: LLM | None = None) -> None:
        self.retriever = retriever
        self.llm = llm if llm is not None else LLM(encode_fn=retriever.encode_texts)
        if getattr(self.llm, "_encode_fn", None) is None:
            self.llm._encode_fn = retriever.encode_texts

    def _rewrite_followup(self, question: str, history: list[dict]) -> str:
        if not history:
            return question
        if not self.llm.has_generative_llm:
            return carry_context_query(question, history)
        turns = [f"{m['role']}: {m['content'][:240]}" for m in history[-4:]]
        prompt = (
            "Conversation:\n"
            + "\n".join(turns)
            + f"\n\nRewrite the follow-up question as a standalone ArXiv search query. "
            f"Return only the query.\nFollow-up: {question}"
        )
        try:
            out = self.llm.complete_text(prompt, max_tokens=64)
            if out:
                first = out.splitlines()[0].strip().strip('"').strip("'")
                if len(first) >= 6:
                    return first
        except Exception:
            pass
        return carry_context_query(question, history)

    def _llm_grade(self, question: str, chunks: list[dict], fallback_score: float) -> bool:
        if not chunks or not self.llm.has_generative_llm:
            return fallback_score >= cfg.RELEVANCE_THRESHOLD
        ctx = chunks[0]["text"][:700]
        prompt = (
            "Is the passage below actually relevant to answering the question? "
            "Answer with only 'yes' or 'no'.\n\n"
            f"Question: {question}\n\nPassage: {ctx}"
        )
        try:
            out = (self.llm.complete_text(prompt, max_tokens=8) or "").lower().strip()
            if out.startswith("yes"):
                return True
            if out.startswith("no"):
                return False
        except Exception:
            pass
        return fallback_score >= cfg.RELEVANCE_THRESHOLD

    def _reformulate_for_retry(self, question: str) -> str:
        if self.llm.has_generative_llm:
            prompt = (
                "Rewrite this research question into concise technical keywords for searching "
                "ArXiv AI/ML abstracts. Return only the rewritten query.\n"
                f"Question: {question}"
            )
            try:
                out = self.llm.complete_text(prompt, max_tokens=48)
                if out:
                    first = out.splitlines()[0].strip().strip('"').strip("'")
                    if len(first) >= 6:
                        return first
            except Exception:
                pass
        return heuristic_rewrite(question)

    def decide(
        self,
        question: str,
        history: list[dict] | None = None,
        top_k: int = cfg.FUSED_TOP_K,
        rerank: bool = True,
        mode: str | None = None,
        categories: Iterable[str] | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        low_threshold: float | None = None,
        high_threshold: float | None = None,
        rel_threshold: float | None = None,
        allow_retry: bool = True,
    ) -> tuple[list[dict], list[float], str, bool, bool, str, RetrievalTrace]:
        """Run retrieval + CRAG gating. Returns (chunks, scores, query_used, rewritten, refused, decision, trace)."""
        history = history or []
        low = cfg.AMBIGUOUS_LOW if low_threshold is None else low_threshold
        high = cfg.AMBIGUOUS_HIGH if high_threshold is None else high_threshold
        rel_thr = cfg.RELEVANCE_THRESHOLD if rel_threshold is None else rel_threshold

        query = self._rewrite_followup(question, history) if history else question.strip()
        rewritten = query != question.strip()

        chunks, scores, trace = self.retriever.retrieve_full(
            query,
            top_k=top_k,
            rerank=rerank,
            mode=mode,
            categories=categories,
            year_min=year_min,
            year_max=year_max,
        )

        if not chunks:
            return [], [], query, rewritten, True, "no_candidates", trace

        if not rerank or (mode is not None and mode != "hybrid_rerank"):
            # Scores are RRF/BM25/cosine rather than cross-encoder logits; accept top hits.
            return chunks, scores, query, rewritten, False, "non_reranked_accepted", trace

        max_score = max(scores)
        decision = "low_confidence_refusal"
        relevant = False

        if max_score >= high:
            relevant = True
            decision = "high_confidence"
        elif max_score >= low:
            if self.llm.has_generative_llm:
                relevant = self._llm_grade(question, chunks, max_score)
                decision = "llm_verified" if relevant else "llm_rejected"
            else:
                relevant = max_score >= rel_thr
                decision = "threshold_accepted" if relevant else "threshold_rejected"

        if not relevant and allow_retry and not rewritten:
            alt = self._reformulate_for_retry(question)
            if alt and alt.lower() != query.lower():
                chunks2, scores2, trace2 = self.retriever.retrieve_full(
                    alt,
                    top_k=top_k,
                    rerank=rerank,
                    mode=mode,
                    categories=categories,
                    year_min=year_min,
                    year_max=year_max,
                )
                ms2 = max(scores2) if scores2 else float("-inf")
                if ms2 >= high or (ms2 >= rel_thr and ms2 > max_score):
                    chunks, scores, query, trace = chunks2, scores2, alt, trace2
                    rewritten = True
                    relevant = True
                    decision = "rewritten_accepted"

        return chunks, scores, query, rewritten, (not relevant), decision, trace

    def retrieve_and_decide(
        self,
        question: str,
        history: list[dict] | None = None,
        top_k: int = cfg.FUSED_TOP_K,
        rerank: bool = True,
        **kwargs,
    ):
        """Backwards-compatible 5-tuple interface."""
        chunks, scores, query, rewritten, refused, _, _ = self.decide(
            question, history=history, top_k=top_k, rerank=rerank, **kwargs
        )
        return chunks, scores, query, rewritten, refused

    def run(
        self,
        question: str,
        history: list[dict] | None = None,
        top_k: int = cfg.FUSED_TOP_K,
        rerank: bool = True,
        **kwargs,
    ) -> RagResult:
        t0 = time.perf_counter()
        chunks, scores, query, rewritten, refused, decision, trace = self.decide(
            question, history=history, top_k=top_k, rerank=rerank, **kwargs
        )
        t_gen = time.perf_counter()
        if refused:
            answer = REFUSAL
            citations = {"cited": [], "valid_cited": [], "invalid_cited": [], "has_citation": False, "citation_precision": 0.0}
        else:
            answer = self.llm.generate(question, chunks)
            citations = validate_citations(answer, chunks)
        gen_ms = (time.perf_counter() - t_gen) * 1000
        total_ms = (time.perf_counter() - t0) * 1000
        trace_dict = trace.as_dict()
        trace_dict["generate_ms"] = round(gen_ms, 2)
        trace_dict["pipeline_total_ms"] = round(total_ms, 2)
        return RagResult(
            answer=answer,
            chunks=chunks,
            scores=scores,
            query_used=query,
            original_query=question,
            rewritten=rewritten,
            refused=refused,
            decision=decision,
            citations=citations,
            trace=trace_dict,
        )

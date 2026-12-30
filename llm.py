"""Answer generation with citation validation and zero-key extractive fallback.

Provider priority:
1. Groq API (if GROQ_API_KEY is set)
2. HuggingFace Router Inference API (if HF_TOKEN is set)
3. Ollama (if OLLAMA_HOST and OLLAMA_MODEL are set)
4. Local seq2seq model (only if LOCAL_LLM is explicitly set)
5. Extractive citation-linked synthesis (default, zero API keys, zero hallucinations)
"""
from __future__ import annotations

import re
from typing import Iterator

import numpy as np

import config as cfg

SYSTEM_PROMPT = (
    "You are PaperMind, a research assistant over 30,000 ArXiv AI/ML papers "
    "(cs.AI, cs.LG, cs.CL, cs.CV, stat.ML). Answer using only the supplied "
    "context passages. Cite sources inline as [arxiv_id] after each claim. "
    "If the context does not answer the question, say so plainly. Never invent citations."
)

_CITATION_RE = re.compile(r"\[(\d{4}\.\d{4,5}(?:v\d+)?)\]")
_ABBREV_RE = re.compile(
    r"\b(?:e\.g|i\.e|et al|fig|eq|sec|vs|dr|prof|mr|mrs|no|cf|al|resp|approx|etc)\.",
    re.IGNORECASE,
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\(])")
_WORD_RE = re.compile(r"[a-z0-9]{2,}")


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def extract_citations(text: str) -> list[str]:
    """Return unique cited arXiv IDs in order of appearance."""
    seen: set[str] = set()
    out: list[str] = []
    for m in _CITATION_RE.findall(text):
        if m not in seen:
            seen.add(m)
            out.append(m)
    return out


def validate_citations(text: str, chunks: list[dict]) -> dict:
    """Measure citation coverage and validity against retrieved chunks."""
    cited = extract_citations(text)
    valid_ids = {c["arxiv_id"] for c in chunks}
    valid_cited = [cid for cid in cited if cid in valid_ids]
    invalid_cited = [cid for cid in cited if cid not in valid_ids]
    precision = (len(valid_cited) / len(cited)) if cited else 0.0
    return {
        "cited": cited,
        "valid_cited": valid_cited,
        "invalid_cited": invalid_cited,
        "has_citation": len(valid_cited) > 0,
        "citation_precision": round(precision, 4),
    }


def split_sentences(text: str) -> list[str]:
    """Split an abstract into clean sentences while preserving abbreviations and decimals."""
    clean = re.sub(r"\s+", " ", text or "").strip()
    if not clean:
        return []
    # Protect common abbreviations and decimal numbers with temporary placeholder.
    protected = _ABBREV_RE.sub(lambda m: m.group(0).replace(".", "<DOT>"), clean)
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    raw_parts = _SENT_SPLIT_RE.split(protected)
    out = []
    for p in raw_parts:
        s = p.replace("<DOT>", ".").strip()
        if len(s) >= 35:
            out.append(s)
    return out


def build_prompt(question: str, chunks: list[dict]) -> str:
    ctx = "\n\n".join(
        f"[{c['arxiv_id']}] ({c.get('year', '')}, {c.get('primary_category', '')}) "
        f"{c['title']}\n{c.get('abstract', c['text'])}"
        for c in chunks
    )
    return (
        "Answer the question strictly from the context below. "
        "Cite each supporting paper inline as [arxiv_id].\n\n"
        f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"
    )


def _clean_md_row(line: str) -> str:
    cells = [c.strip() for c in line.strip().strip("|").split("|") if c.strip()]
    return " | ".join(cells)


def _extract_table_lines(question: str, chunk: dict, max_rows: int = 5) -> list[str]:
    """Return the most relevant rows from a Markdown table alongside header/context."""
    body = chunk.get("abstract") or chunk.get("text", "")
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    ctx_lines = [ln for ln in lines if ln.startswith("Context:")][:1]
    table_lines = [ln for ln in lines if ln.startswith("|") and not re.match(r"^\|[\s\-:|]+\|$", ln)]
    if not table_lines:
        return []
    q_words = set(_WORD_RE.findall(question.lower()))
    header = _clean_md_row(table_lines[0])
    scored = []
    for idx, ln in enumerate(table_lines[1:]):
        cleaned = _clean_md_row(ln)
        if not cleaned:
            continue
        w = set(_WORD_RE.findall(cleaned.lower()))
        ov = len(q_words & w)
        scored.append((ov, -idx, idx, cleaned))
    scored.sort(reverse=True)
    picked_idx = sorted(x[2] for x in scored[:max_rows])
    by_idx = {x[2]: x[3] for x in scored}
    picked = [by_idx[i] for i in picked_idx]
    parts = []
    if ctx_lines:
        parts.append(ctx_lines[0].replace("Context:", "").strip()[:180])
    if header:
        parts.append(f"Columns: {header}")
    parts.extend(picked)
    return [f"{'; '.join(parts)} [{chunk['arxiv_id']}]"]


def _extractive_synthesize(
    question: str,
    chunks: list[dict],
    encode_fn=None,
    max_sentences: int = 4,
) -> str:
    """Select diverse, query-relevant sentences (or intact table rows) with inline citations."""
    if not chunks:
        return "No relevant papers were found in the index."

    # Keep structured financial table rows grounded with their headers and units.
    top_chunk = chunks[0]
    if top_chunk.get("primary_category") == "table":
        t_lines = _extract_table_lines(question, top_chunk, max_rows=6)
        if t_lines:
            header = f"From **{top_chunk['title']}** [{top_chunk['arxiv_id']}]:"
            extras = [f"- {ln}" for ln in t_lines]
            # Optionally attach one supporting sentence/row from the 2nd chunk if also high relevance.
            for alt in chunks[1:3]:
                if alt.get("primary_category") == "table":
                    alt_lines = _extract_table_lines(question, alt, max_rows=3)
                    if alt_lines:
                        extras.append(f"- {alt_lines[0]}")
                        break
            return header + "\n\n" + "\n".join(extras)

    q_words = set(_WORD_RE.findall(question.lower()))
    candidates: list[dict] = []
    for rank, c in enumerate(chunks[:4]):
        abstract = c.get("abstract") or c.get("text", "")
        if "Abstract:" in abstract:
            abstract = abstract.split("Abstract:", 1)[-1].strip()
        # Strip bracketed chunk-type prefixes before sentence splitting.
        abstract = re.sub(r"^\[(?:Table|Figure/Chart|Prose)[^\]]*\]\s*", "", abstract).strip()
        sents = split_sentences(abstract)
        if not sents:
            continue
        # Keep up to 14 sentences per chunk so synthesis sees full context.
        for s_idx, sent in enumerate(sents[:14]):
            s_words = set(_WORD_RE.findall(sent.lower()))
            lex = (len(q_words & s_words) / len(q_words)) if q_words else 0.0
            rank_bonus = 1.0 / (rank + 1)
            pos_bonus = 0.04 if s_idx in (1, 2, 3) else 0.0
            candidates.append({
                "arxiv_id": c["arxiv_id"],
                "title": c["title"],
                "year": c.get("year", ""),
                "sent": sent,
                "rank": rank,
                "lex": lex,
                "base_score": 0.25 * lex + 0.14 * rank_bonus + pos_bonus,
            })

    if not candidates:
        top = chunks[0]
        body = top.get("abstract", top.get("text", ""))[:320].rstrip()
        return f"From **{top['title']}** ({top.get('year', '')}): {body}... [{top['arxiv_id']}]"

    sent_vecs = None
    if encode_fn is not None:
        try:
            q_vec = encode_fn([question])[0]
            sent_vecs = encode_fn([c["sent"] for c in candidates])
            sims = sent_vecs @ q_vec
            for c, sim in zip(candidates, sims):
                c["score"] = float(sim) + c["base_score"]
        except Exception:
            sent_vecs = None

    if sent_vecs is None:
        for c in candidates:
            c["score"] = c["base_score"] + 0.5 * c["lex"]

    order = sorted(range(len(candidates)), key=lambda i: candidates[i]["score"], reverse=True)
    picked: list[int] = []
    per_paper: dict[str, int] = {}

    for idx in order:
        cand = candidates[idx]
        # Prefer breadth across top papers (at most 2 sentences from any single paper).
        if per_paper.get(cand["arxiv_id"], 0) >= 2:
            continue
        if sent_vecs is not None and picked:
            if max(float(sent_vecs[idx] @ sent_vecs[p]) for p in picked) > 0.86:
                continue
        picked.append(idx)
        per_paper[cand["arxiv_id"]] = per_paper.get(cand["arxiv_id"], 0) + 1
        if len(picked) >= max_sentences:
            break

    # Keep top paper represented if diversity filtering missed it.
    if picked and not any(candidates[i]["rank"] == 0 for i in picked):
        best_top = max((i for i in range(len(candidates)) if candidates[i]["rank"] == 0), key=lambda i: candidates[i]["score"])
        picked[0] = best_top

    lead = candidates[picked[0]]
    cited_papers: list[str] = []
    for i in picked:
        aid = candidates[i]["arxiv_id"]
        if aid not in cited_papers:
            cited_papers.append(aid)

    header = (
        f"Closest match: **{lead['title']}** ({lead['year']}) [{lead['arxiv_id']}]."
        if len(cited_papers) == 1
        else f"Based on {len(cited_papers)} retrieved papers (top match: **{lead['title']}**, {lead['year']}):"
    )
    bullets = [f"- {candidates[i]['sent']} [{candidates[i]['arxiv_id']}]" for i in picked]
    return header + "\n\n" + "\n".join(bullets)


class LLM:
    def __init__(self, encode_fn=None) -> None:
        self.mode = "extractive"
        self._encode_fn = encode_fn
        self._client = None
        self._local = None
        self._tok = None

        if cfg.GROQ_API_KEY:
            try:
                from groq import Groq
                self._client = Groq(api_key=cfg.GROQ_API_KEY)
                self.mode = "groq"
                return
            except Exception:
                pass

        if cfg.HF_TOKEN:
            self.mode = "hf"
            return

        if cfg.OLLAMA_HOST and cfg.OLLAMA_MODEL:
            self.mode = "ollama"
            return

        if cfg.LOCAL_LLM:
            try:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
                self._tok = AutoTokenizer.from_pretrained(cfg.LOCAL_LLM)
                self._local = AutoModelForSeq2SeqLM.from_pretrained(cfg.LOCAL_LLM)
                self.mode = "local"
                return
            except Exception:
                pass

        self.mode = "extractive"

    @property
    def has_generative_llm(self) -> bool:
        return self.mode in ("groq", "hf", "ollama", "local")

    def complete_text(self, prompt: str, system: str = "", max_tokens: int = 128) -> str | None:
        """Plain completion helper for CRAG grading and query rewriting (never appends citations)."""
        if self.mode == "groq" and self._client is not None:
            msgs = []
            if system:
                msgs.append({"role": "system", "content": system})
            msgs.append({"role": "user", "content": prompt})
            resp = self._client.chat.completions.create(
                model=cfg.GROQ_MODEL,
                messages=msgs,
                temperature=0.0,
                max_tokens=max_tokens,
            )
            return _strip_think(resp.choices[0].message.content or "")

        if self.mode == "hf":
            import requests
            url = "https://router.huggingface.co/v1/chat/completions"
            msgs = ([{"role": "system", "content": system}] if system else []) + [
                {"role": "user", "content": prompt}
            ]
            r = requests.post(
                url,
                headers={"Authorization": f"Bearer {cfg.HF_TOKEN}"},
                json={"model": cfg.HF_MODEL, "messages": msgs, "max_tokens": max_tokens, "temperature": 0.0},
                timeout=45,
            )
            r.raise_for_status()
            data = r.json()
            return data["choices"][0]["message"]["content"].strip()

        if self.mode == "ollama":
            import requests
            url = cfg.OLLAMA_HOST.rstrip("/") + "/api/generate"
            r = requests.post(
                url,
                json={
                    "model": cfg.OLLAMA_MODEL,
                    "prompt": f"{system}\n\n{prompt}" if system else prompt,
                    "stream": False,
                    "options": {"temperature": 0.0, "num_predict": max_tokens},
                },
                timeout=60,
            )
            r.raise_for_status()
            return r.json().get("response", "").strip()

        if self.mode == "local" and self._local is not None and self._tok is not None:
            inputs = self._tok(prompt, return_tensors="pt", truncation=True, max_length=512)
            out_ids = self._local.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
            return self._tok.decode(out_ids[0], skip_special_tokens=True).strip()

        return None

    def _ensure_citations(self, answer: str, chunks: list[dict]) -> str:
        if not chunks:
            return answer
        if validate_citations(answer, chunks)["has_citation"]:
            return answer
        src = ", ".join(f"[{c['arxiv_id']}]" for c in chunks[:3])
        return answer.rstrip() + f"\n\nSources: {src}"

    def generate(self, question: str, chunks: list[dict]) -> str:
        if not chunks:
            return "No relevant papers were found in the index."

        if self.mode in ("groq", "hf", "ollama"):
            prompt = build_prompt(question, chunks)
            try:
                out = self.complete_text(prompt, system=SYSTEM_PROMPT, max_tokens=512)
                if out:
                    return self._ensure_citations(out, chunks)
            except Exception:
                # Fall back cleanly to grounded extractive summary rather than breaking chat.
                pass

        if self.mode == "local" and self._local is not None:
            top = chunks[0]
            ctx = top.get("abstract", top.get("text", ""))
            flan_prompt = (
                f"Answer the question concisely from the context.\n"
                f"Question: {question}\nContext: {top['title']}. {ctx}"
            )
            try:
                ans = self.complete_text(flan_prompt, max_tokens=160) or ""
                if len(ans) >= 16 and not ans.lower().startswith("title:"):
                    return self._ensure_citations(ans, chunks)
            except Exception:
                pass

        return _extractive_synthesize(question, chunks, encode_fn=self._encode_fn)

    def stream(self, question: str, chunks: list[dict]) -> Iterator[str]:
        if self.mode == "groq" and self._client is not None and chunks:
            prompt = build_prompt(question, chunks)
            acc: list[str] = []
            try:
                resp = self._client.chat.completions.create(
                    model=cfg.GROQ_MODEL,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.2,
                    max_tokens=512,
                    stream=True,
                )
                for event in resp:
                    delta = event.choices[0].delta.content or ""
                    if delta:
                        acc.append(delta)
                        yield delta
                full = "".join(acc)
                if not validate_citations(full, chunks)["has_citation"]:
                    yield "\n\nSources: " + ", ".join(f"[{c['arxiv_id']}]" for c in chunks[:3])
                return
            except Exception:
                pass

        text = self.generate(question, chunks)
        lines = text.splitlines(keepends=True)
        for line in lines:
            yield line

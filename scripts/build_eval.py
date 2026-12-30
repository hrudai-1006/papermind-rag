"""Generate a stratified, low-overlap val/test retrieval + refusal benchmark over the 30k corpus."""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config as cfg
from db import PaperStore

_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_BANNED_RE = re.compile(
    r"\b(?:this paper|the paper|the authors|these authors|in this study|the proposed|"
    r"we propose|their method|this work|this study)\b",
    re.IGNORECASE,
)

# Easy out-of-domain questions (non-ML everyday topics)
EASY_OOD_VAL = [
    "How do I make fluffy buttermilk pancakes from scratch?",
    "What is the best time of year to visit Kyoto for cherry blossoms?",
    "How do I unclog a bathroom sink without harsh chemicals?",
    "Who won the 2018 World Cup final in Russia?",
    "What are the symptoms of a sprained ankle versus a fracture?",
    "How do I prune tomato plants to get more fruit?",
    "What is the difference between baking soda and baking powder?",
    "How long does it take to drive from Los Angeles to San Francisco?",
    "What is the boiling point of water at high altitude?",
    "How do I remove red wine stains from a white carpet?",
    "Which countries share a border with Switzerland?",
    "How do I tune an acoustic guitar by ear?",
    "What are the main causes of inflation in consumer goods?",
    "How do I stop my dog from pulling on the leash?",
    "What temperature should I roast a whole chicken in the oven?",
]

EASY_OOD_TEST = [
    "What is the best recipe for chocolate cake?",
    "How do I fix a leaking kitchen faucet?",
    "What are the symptoms of the common cold?",
    "Who won the 2022 FIFA World Cup?",
    "How do I change a flat car tire on the highway?",
    "What is the capital of Australia?",
    "How do I bake crusty sourdough bread at home?",
    "What is the population of Tokyo right now?",
    "How do I train a golden retriever puppy to sit?",
    "What is the fastest way to peel hard-boiled eggs?",
    "How many grams of protein are in a large chicken breast?",
    "What causes the northern lights in the Arctic sky?",
    "How do I patch a small hole in drywall?",
    "Which Roman emperor built the Colosseum?",
    "How do I care for a fiddle leaf fig houseplant?",
    "What is the difference between espresso and cold brew coffee?",
    "How do I tie a Windsor knot for a necktie?",
    "What documents do I need to renew a US passport?",
    "How do I clean cast iron cookware without rusting it?",
    "What is the shelf life of unopened almond milk?",
    "How do I calculate compound interest on a savings account?",
    "What is the tallest mountain peak in South America?",
    "How do I stop onions from making my eyes water when chopping?",
    "Which vitamin deficiency causes brittle fingernails?",
    "How do I winterize an outdoor garden hose?",
    "What is the rules difference between rugby union and rugby league?",
    "How do I bleach yellowed cotton bedsheets safely?",
    "What is the average gestation period for an elephant?",
    "How do I make homemade pasta dough with only eggs and flour?",
    "What is the best way to remove stubborn stickers from glass jars?",
    "Who composed the Four Seasons violin concertos?",
    "How do I bleed air out of a hot water radiator?",
    "What is the exchange rate between USD and EUR today?",
    "How do I store fresh basil so it stays green longer?",
    "Which planet in our solar system has the shortest day?",
]

# Hard AI-adjacent unanswerable questions (contain ML keywords so naive BM25/embeddings get fooled!)
HARD_OOD_VAL = [
    "What was NVIDIA's total quarterly revenue from data center GPUs in Q3 2025?",
    "How much does an OpenAI ChatGPT Pro monthly subscription cost right now?",
    "What is the exact release date for GPT-6?",
    "How do I fix a CUDA out-of-memory error in my local Docker container on Ubuntu 24.04?",
    "Should I learn PyTorch or TensorFlow first to get an entry-level ML job?",
    "What is the current stock price of Anthropic or Alphabet today?",
    "Can you give me legal advice on whether my startup violates the EU AI Act?",
    "Which MacBook Pro RAM configuration should I buy for running local LLMs?",
    "How do I reset my forgotten HuggingFace account password?",
    "Who is the current CEO of DeepMind and what is their salary?",
    "How do I install faiss-cpu on Windows 11 with conda without DLL errors?",
    "What laptop GPU gives the best FPS per dollar for gaming and Stable Diffusion?",
    "Can you write a cover letter for a machine learning engineer role at Stripe?",
    "Why is my Streamlit Cloud deployment stuck on installing requirements?",
    "What is the average total compensation for a senior LLM engineer in San Francisco?",
]

HARD_OOD_TEST = [
    "What was OpenAI's annual recurring revenue reported in late 2025?",
    "How much does an H100 GPU instance cost per hour on AWS right now?",
    "When will Anthropic release Claude 5 to the public?",
    "How do I resolve a pip dependency conflict between numpy 2 and torch on macOS?",
    "What is the best Coursera course to learn transformer architecture from scratch?",
    "How many employees currently work at Mistral AI in Paris?",
    "What is Meta's stock ticker symbol and current market cap?",
    "How do I configure nginx reverse proxy timeouts for my FastAPI LLM endpoint?",
    "Should I do a PhD in machine learning or join a startup after undergrad?",
    "What is the API rate limit for Groq's free developer tier today?",
    "How do I set up GitHub Actions secrets for my OpenAI API key?",
    "Which cloud provider offers the cheapest A100 spot instances in Europe?",
    "Can you review my resume bullet points for an AI engineer internship?",
    "Why does my VS Code Python interpreter not detect my .venv packages?",
    "How many monthly active users does Perplexity AI currently have?",
    "What are the terms of service for commercial resale of Google Gemini API output?",
    "How do I upgrade my NVIDIA driver from 535 to 550 on Debian 12?",
    "Where can I buy a used RTX 4090 graphics card under $1,200?",
    "How do I format a BibTeX entry for a NeurIPS paper in Overleaf?",
    "Who won the Kaggle Titanic competition leaderboard yesterday?",
    "What is the latency of AWS Bedrock in the us-west-2 region right now?",
    "How do I pass a machine learning system design interview at Google?",
    "What visa sponsorship does Scale AI offer for international ML engineers?",
    "How do I fix a CORS error when calling a local Ollama server from React?",
    "Which desk chair is most comfortable for long deep learning coding sessions?",
    "How much funding did xAI raise in its most recent Series C round?",
    "How do I cancel my GitHub Copilot individual subscription billing?",
    "Can you generate a LinkedIn post announcing my new RAG project?",
    "What is the warranty period on a brand new NVIDIA Jetson Orin Nano?",
    "How do I migrate my Pinecone billing plan from starter to serverless?",
    "What was Sam Altman's keynote schedule at the last OpenAI DevDay?",
    "How do I resolve an SSL certificate error when downloading models from HuggingFace?",
    "What is the best mechanical keyboard for writing Python and PyTorch code?",
    "How do I negotiate a signing bonus for an applied scientist offer?",
    "Does Apple allow third-party AI coding assistants inside Xcode Cloud?",
]


def token_overlap(a: str, b: str) -> float:
    ta = set(_WORD_RE.findall(a.lower()))
    tb = set(_WORD_RE.findall(b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta)


def sample_eval_papers(store: PaperStore, total: int, seed: int) -> list[dict]:
    """Stratify evenly across cs.CL, cs.AI, cs.LG, cs.CV."""
    buckets: dict[str, list[int]] = collections.defaultdict(list)
    rows = store.conn.execute("SELECT id, primary_category, categories FROM papers").fetchall()
    for doc_id, primary, cats in rows:
        cat_set = set((cats or "").split())
        if "cs.CL" in cat_set:
            buckets["cs.CL"].append(int(doc_id))
        elif primary in ("cs.AI", "cs.LG", "cs.CV"):
            buckets[primary].append(int(doc_id))

    rng = np.random.default_rng(seed)
    per_cat = total // 4
    chosen_ids: list[int] = []
    # Draw extra candidates so we can discard any rejected generations cleanly.
    for cat in ("cs.CL", "cs.AI", "cs.LG", "cs.CV"):
        pool = buckets[cat]
        perm = rng.permutation(len(pool))
        take = min(len(pool), int(per_cat * 1.8) + 20)
        chosen_ids.extend(pool[int(j)] for j in perm[:take])

    doc_map = store.get_many(chosen_ids)
    out = []
    for cat in ("cs.CL", "cs.AI", "cs.LG", "cs.CV"):
        pool = [doc_map[i] for i in chosen_ids if doc_map.get(i)]
    # Group cleanly by assigned bucket.
    assigned: dict[str, list[dict]] = collections.defaultdict(list)
    for did in chosen_ids:
        doc = doc_map.get(did)
        if not doc:
            continue
        b = "cs.CL" if "cs.CL" in doc["categories"] else doc["primary_category"]
        doc["_bucket"] = b
        assigned[b].append(doc)
    return [doc for cat in ("cs.CL", "cs.AI", "cs.LG", "cs.CV") for doc in assigned[cat]]


def clean_question(raw: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    lines = [ln.strip().strip('"').strip("'").lstrip("-*0123456789. ") for ln in s.splitlines() if ln.strip()]
    if not lines:
        return ""
    q = lines[0]
    q = re.sub(r"^(?:question|query)\s*:\s*", "", q, flags=re.IGNORECASE).strip()
    q = q.strip('"').strip("'").strip()
    if not q.endswith("?"):
        q = q.rstrip(".") + "?"
    return q


def generate_questions_batch(
    docs: list[dict],
    tok,
    model,
    device: str,
    batch_size: int = 8,
) -> list[str]:
    prompts = []
    for d in docs:
        abstract = d["abstract"][:1100]
        messages = [
            {
                "role": "system",
                "content": (
                    "You write realistic search questions for an AI research literature engine. "
                    "Given an abstract, write ONE concise natural-language question (10-24 words) "
                    "that this paper specifically helps answer. Paraphrase in everyday technical "
                    "terms. Do NOT copy the title verbatim, do NOT say 'this paper' or 'the authors', "
                    "and do NOT include quotes or explanations. Output only the question."
                ),
            },
            {
                "role": "user",
                "content": f"Abstract:\n{abstract}\n\nWrite one specific question:",
            },
        ]
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if "qwen3" in tok.name_or_path.lower():
            kwargs["enable_thinking"] = False
        txt = tok.apply_chat_template(messages, **kwargs)
        prompts.append(txt)

    outputs: list[str] = []
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=640).to(device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=56,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        prompt_len = enc["input_ids"].shape[1]
        for j in range(len(batch)):
            text = tok.decode(gen[j][prompt_len:], skip_special_tokens=True)
            outputs.append(clean_question(text))
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-size", type=int, default=60)
    parser.add_argument("--test-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    store = PaperStore(cfg.PAPERS_DB, cfg.PAPERS_DB_GZ)
    total_needed = args.val_size + args.test_size
    candidates = sample_eval_papers(store, total_needed, args.seed)
    by_bucket: dict[str, list[dict]] = collections.defaultdict(list)
    for d in candidates:
        by_bucket[d["_bucket"]].append(d)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device = args.device
    if device == "cpu":
        torch.set_num_threads(8)
    print(f"Loading {args.model} on {device} for paraphrased query generation...")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=torch.float16 if device != "cpu" else torch.float32,
    ).to(device)
    model.eval()

    per_bucket_val = args.val_size // 4
    per_bucket_test = args.test_size // 4
    per_bucket_need = per_bucket_val + per_bucket_test

    val_items: list[dict] = []
    test_items: list[dict] = []

    for cat in ("cs.CL", "cs.AI", "cs.LG", "cs.CV"):
        pool = by_bucket[cat]
        accepted: list[dict] = []
        cursor = 0
        while len(accepted) < per_bucket_need and cursor < len(pool):
            chunk = pool[cursor:cursor + args.batch_size * 2]
            cursor += len(chunk)
            qs = generate_questions_batch(chunk, tok, model, device, batch_size=args.batch_size)
            for doc, q in zip(chunk, qs):
                words = q.split()
                if not q or len(words) < 7 or len(words) > 30:
                    continue
                if _BANNED_RE.search(q):
                    continue
                title_ov = token_overlap(q, doc["title"])
                abs_ov = token_overlap(q, doc["abstract"])
                # Reject near-verbatim title copies so we benchmark real semantic retrieval.
                if title_ov > 0.45:
                    continue
                accepted.append({
                    "question": q,
                    "gold_arxiv_ids": [doc["arxiv_id"]],
                    "bucket": cat,
                    "primary_category": doc["primary_category"],
                    "year": doc["year"],
                    "title_overlap": round(title_ov, 3),
                    "abstract_overlap": round(abs_ov, 3),
                })
                if len(accepted) >= per_bucket_need:
                    break
        print(f"  {cat}: accepted {len(accepted)}/{per_bucket_need} (scanned {cursor})")
        val_items.extend(accepted[:per_bucket_val])
        test_items.extend(accepted[per_bucket_val:per_bucket_need])

    store.close()

    cfg.EVAL_VAL_JSON.write_text(json.dumps(val_items, indent=2, ensure_ascii=False))
    cfg.EVAL_TEST_JSON.write_text(json.dumps(test_items, indent=2, ensure_ascii=False))

    refusal_val = (
        [{"question": q, "kind": "easy_ood"} for q in EASY_OOD_VAL]
        + [{"question": q, "kind": "hard_ai_ood"} for q in HARD_OOD_VAL]
    )
    refusal_test = (
        [{"question": q, "kind": "easy_ood"} for q in EASY_OOD_TEST]
        + [{"question": q, "kind": "hard_ai_ood"} for q in HARD_OOD_TEST]
    )
    cfg.REFUSAL_VAL_JSON.write_text(json.dumps(refusal_val, indent=2, ensure_ascii=False))
    cfg.REFUSAL_TEST_JSON.write_text(json.dumps(refusal_test, indent=2, ensure_ascii=False))

    avg_t_ov = np.mean([x["title_overlap"] for x in test_items])
    avg_a_ov = np.mean([x["abstract_overlap"] for x in test_items])
    print(f"Wrote val={len(val_items)} test={len(test_items)} | mean title overlap={avg_t_ov:.3f}, abstract overlap={avg_a_ov:.3f}")
    print(f"Wrote refusal val={len(refusal_val)} test={len(refusal_test)}")


if __name__ == "__main__":
    main()

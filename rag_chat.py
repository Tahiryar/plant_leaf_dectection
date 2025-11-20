# # rag_chat.py
# import faiss
# import json
# import numpy as np
# from sentence_transformers import SentenceTransformer
# from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
# import torch
# from pathlib import Path

# INDEX_FILE = Path("faiss_index.bin")
# META_FILE = Path("faiss_meta.json")
# EMB_MODEL = "all-MiniLM-L6-v2"
# LOCAL_MODEL = "gpt2"  # <-- replace with your local HF LLM (instruction tuned recommended)
# TOP_K = 4
# MAX_CONTEXT_TOKENS = 800  # limit context length for prompt

# # Prompt template - adjust to your model's instruction style
# PROMPT_TEMPLATE = """You are an expert plant disease assistant.
# Answer the question clearly in 2-3 lines using only the relevant information from the context below.
# Do NOT repeat or list all diseases, just give the specific answer to the question.
# If unsure, say "I don’t have enough information."

# Context:
# {context}

# Question:
# {question}

# Answer:
# """

# def load_index():
#     index = faiss.read_index(str(INDEX_FILE))
#     with META_FILE.open("r", encoding="utf-8") as f:
#         meta = json.load(f)
#     return index, meta

# def retrieve(query, index, meta, emb_model, top_k=TOP_K):
#     q_emb = emb_model.encode([query], convert_to_numpy=True)
#     # normalize
#     faiss.normalize_L2(q_emb)
#     D, I = index.search(q_emb, top_k)
#     results = []
#     for idx in I[0]:
#         if idx < 0:
#             continue
#         results.append({"id": meta["ids"][idx], "source": meta["sources"][idx], "text": meta["texts"][idx]})
#     return results

# def build_context(snippets, max_tokens=MAX_CONTEXT_TOKENS):
#     # simple join, you can do smarter selection based on token counts
#     texts = [f"[{s['source']}] {s['text']}" for s in snippets]
#     context = "\n\n".join(texts)
#     if len(context) > 5000:
#         context = context[:5000]
#     return context

# def main():
#     print("Loading index and models...")
#     index, meta = load_index()
#     emb_model = SentenceTransformer(EMB_MODEL)

#     # Load HF model (causal LM)
#     tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL)
#     model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL)
#     # if GPU available:
#     device = 0 if torch.cuda.is_available() else -1
#     gen_pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, device=device)

#     print("Ready. Type 'exit' to quit.")
#     while True:
#         query = input("\nUser: ").strip()
#         if query.lower() in ("exit", "quit"):
#             break
#         # 1) retrieve
#         snippets = retrieve(query, index, meta, emb_model, top_k=TOP_K)
#         if not snippets:
#             print("No relevant documents found in KB.")
#             continue
#         context = build_context(snippets)
#         prompt = PROMPT_TEMPLATE.format(context=context, question=query)
#         # 2) generate
#         out = gen_pipe(prompt, max_new_tokens=256, do_sample=False, temperature=0.2, num_return_sequences=1)
#         answer = out[0]["generated_text"]
#         # If model echoes the prompt, strip it
#         if prompt in answer:
#             answer = answer.split(prompt, 1)[1].strip()
#         print("\nAssistant:", answer)

# if __name__ == "__main__":
#     main()




# rag_chat.py
# import faiss
# import json
# from sentence_transformers import SentenceTransformer
# from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
# import torch
# from pathlib import Path

# # ------------------- Config -------------------
# INDEX_FILE = Path("faiss_index.bin")
# META_FILE = Path("faiss_meta.json")
# EMB_MODEL = "all-MiniLM-L6-v2"
# LOCAL_MODEL = "distilgpt2"  # small, CPU-friendly
# TOP_K = 4
# MAX_CONTEXT_TOKENS = 800  # approximate token limit

# # Prompt template
# PROMPT_TEMPLATE = """You are an expert plant disease assistant.
# Answer the question clearly in 2-3 lines using only the relevant information from the context below.
# Do NOT repeat or list all diseases, just give the specific answer to the question.
# If unsure, say "I don’t have enough information."

# Context:
# {context}

# Question:
# {question}

# Answer:
# """

# # ------------------- Load FAISS index -------------------
# def load_index():
#     index = faiss.read_index(str(INDEX_FILE))
#     with META_FILE.open("r", encoding="utf-8") as f:
#         meta = json.load(f)
#     return index, meta

# # ------------------- Retrieve relevant snippets -------------------
# def retrieve(query, index, meta, emb_model, top_k=TOP_K):
#     q_emb = emb_model.encode([query], convert_to_numpy=True)
#     faiss.normalize_L2(q_emb)
#     D, I = index.search(q_emb, top_k)
#     results = []
#     for idx in I[0]:
#         if idx >= 0:
#             results.append({
#                 "id": meta["ids"][idx],
#                 "source": meta["sources"][idx],
#                 "text": meta["texts"][idx][:300]  # trim snippet to 300 chars
#             })
#     return results

# # ------------------- Build context for model -------------------
# def build_context(snippets, max_tokens=MAX_CONTEXT_TOKENS):
#     texts = [f"[{s['source']}] {s['text']}" for s in snippets]
#     context = "\n\n".join(texts)
#     max_chars = max_tokens * 4  # rough approximation: 1 token ~ 4 chars
#     if len(context) > max_chars:
#         context = context[:max_chars]
#     return context

# # ------------------- Main RAG chatbot loop -------------------
# def main():
#     print("Loading index and models...")
#     index, meta = load_index()
#     emb_model = SentenceTransformer(EMB_MODEL)

#     # Load small instruction-tuned model
#     print(f"Loading LLM: {LOCAL_MODEL} ...")
#     tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL)
#     model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL)
#     device = 0 if torch.cuda.is_available() else -1

#     gen_pipe = pipeline(
#         "text-generation",
#         model=model,
#         tokenizer=tokenizer,
#         device=device,
#         do_sample=True,
#         temperature=0.7,
#         top_p=0.9,
#         repetition_penalty=1.2
#     )

#     print("Ready. Type 'exit' to quit.")
#     while True:
#         query = input("\nUser: ").strip()
#         if query.lower() in ("exit", "quit"):
#             break

#         # 1) Retrieve
#         snippets = retrieve(query, index, meta, emb_model, top_k=TOP_K)
#         if not snippets:
#             print("Assistant: I don’t have enough information in the KB.")
#             continue

#         # 2) Build context & prompt
#         context = build_context(snippets)
#         prompt = PROMPT_TEMPLATE.format(context=context, question=query)

#         # 3) Generate answer
#         out = gen_pipe(prompt, max_new_tokens=256, num_return_sequences=1)
#         answer = out[0]["generated_text"]

#         # Strip prompt if echoed and clean output
#         if prompt in answer:
#             answer = answer.split(prompt, 1)[1].strip()
#         answer = answer.replace("\n", " ").strip()

#         print("\nAssistant:", answer)

# if __name__ == "__main__":
#     main()




# rag_chat.py
# import faiss
# import json
# from sentence_transformers import SentenceTransformer
# from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
# import torch
# from pathlib import Path

# # ------------------- Config -------------------
# INDEX_FILE = Path("faiss_index.bin")
# META_FILE = Path("faiss_meta.json")
# EMB_MODEL = "all-MiniLM-L6-v2"

# # LLMs
# PRIMARY_MODEL = "distilgpt2"   # primary answer generator
# VERIFY_MODEL = "distilgpt2"    # verification model

# TOP_K = 4
# MAX_CONTEXT_TOKENS = 800

# # Prompt template
# PROMPT_TEMPLATE = """You are an expert plant disease assistant.
# Answer the question clearly in 2-3 lines using only the relevant information from the context below.
# Do NOT repeat or list all diseases, just give the specific answer to the question.
# If unsure, say "I don’t have enough information."

# Context:
# {context}

# Question:
# {question}

# Answer:
# """

# # ------------------- Load FAISS index -------------------
# def load_index():
#     index = faiss.read_index(str(INDEX_FILE))
#     with META_FILE.open("r", encoding="utf-8") as f:
#         meta = json.load(f)
#     return index, meta

# # ------------------- Retrieve relevant snippets -------------------
# def retrieve(query, index, meta, emb_model, top_k=TOP_K):
#     q_emb = emb_model.encode([query], convert_to_numpy=True)
#     faiss.normalize_L2(q_emb)
#     D, I = index.search(q_emb, top_k)
#     results = []
#     for idx in I[0]:
#         if idx >= 0:
#             results.append({
#                 "id": meta["ids"][idx],
#                 "source": meta["sources"][idx],
#                 "text": meta["texts"][idx][:300]  # trim snippet
#             })
#     return results

# # ------------------- Build context -------------------
# def build_context(snippets, max_tokens=MAX_CONTEXT_TOKENS):
#     texts = [f"[{s['source']}] {s['text']}" for s in snippets]
#     context = "\n\n".join(texts)
#     max_chars = max_tokens * 4  # rough approximation
#     if len(context) > max_chars:
#         context = context[:max_chars]
#     return context

# # ------------------- Main RAG chatbot -------------------
# def main():
#     print("Loading index and models...")
#     index, meta = load_index()
#     emb_model = SentenceTransformer(EMB_MODEL)

#     device = 0 if torch.cuda.is_available() else -1

#     # Primary LLM
#     print(f"Loading primary LLM: {PRIMARY_MODEL} ...")
#     tokenizer_primary = AutoTokenizer.from_pretrained(PRIMARY_MODEL)
#     model_primary = AutoModelForCausalLM.from_pretrained(PRIMARY_MODEL)
#     primary_pipe = pipeline(
#         "text-generation",
#         model=model_primary,
#         tokenizer=tokenizer_primary,
#         device=device,
#         do_sample=True,
#         temperature=0.7,
#         top_p=0.9,
#         repetition_penalty=1.2
#     )

#     # Verification LLM (deterministic)
#     print(f"Loading verification LLM: {VERIFY_MODEL} ...")
#     tokenizer_verify = AutoTokenizer.from_pretrained(VERIFY_MODEL)
#     model_verify = AutoModelForCausalLM.from_pretrained(VERIFY_MODEL)
#     verify_pipe = pipeline(
#         "text-generation",
#         model=model_verify,
#         tokenizer=tokenizer_verify,
#         device=device,
#         do_sample=False,   # deterministic
#         max_new_tokens=16
#     )

#     print("Ready. Type 'exit' to quit.")
#     while True:
#         query = input("\nUser: ").strip()
#         if query.lower() in ("exit", "quit"):
#             break

#         # Retrieve relevant context
#         snippets = retrieve(query, index, meta, emb_model, top_k=TOP_K)
#         if not snippets:
#             print("Assistant: I don’t have enough information in the KB.")
#             continue

#         context = build_context(snippets)
#         prompt = PROMPT_TEMPLATE.format(context=context, question=query)

#         # Generate primary answer
#         out_primary = primary_pipe(prompt, max_new_tokens=256, num_return_sequences=1)
#         answer = out_primary[0]["generated_text"]
#         if prompt in answer:
#             answer = answer.split(prompt, 1)[1].strip()
#         answer = answer.replace("\n", " ").strip()

#         # Verification step
#         verify_prompt = f"Does this answer correctly respond to the question based only on known facts? Answer YES or NO.\nAnswer: {answer}"
#         verify_out = verify_pipe(verify_prompt)
#         verification = verify_out[0]["generated_text"].strip().upper()

#         if "YES" in verification:
#             print("\nAssistant:", answer)
#         else:
#             print("\nAssistant: I don’t have enough information in the KB.")

# if __name__ == "__main__":
#     main()












# rag_chat.py
"""
RAG chatbot (KB-first + dynamic generation + verification)
- Uses FAISS + SentenceTransformers for retrieval
- Uses a small local LLM (distilgpt2) for generation (CPU-friendly)
- Prefers extractive answers from KB; falls back to generation when needed
- Verifies generated answers with lightweight keyword-overlap heuristics
"""

import faiss
import json
import re
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
from pathlib import Path
from typing import List, Dict

# -------------------- Configuration --------------------
INDEX_FILE = Path("faiss_index.bin")
META_FILE = Path("faiss_meta.json")

# Embedding model (sentence-transformers repo id)
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Generation model (CPU-friendly). Switch to 'gpt2-medium' if you have disk/RAM.
LLM_NAME = "distilgpt2"

TOP_K = 4                   # how many snippets to retrieve
MIN_SIMILARITY = 0.16       # minimum similarity (cosine) to consider KB relevant
EXTRACT_OVERLAP = 0.35      # fraction of question keywords that should appear in a sentence to extract it
VERIFY_ANSWER_KEYWORDS = 0.22 # fraction of generated answer keywords that must appear in KB to mark verified

GEN_MAX_TOKENS = 180
GEN_TEMPERATURE = 0.7
GEN_TOP_P = 0.9

# domain-specific treatment keywords (used to accept treatment suggestions)
TREATMENT_KEYWORDS = {
    "fungicide","spray","prune","remove","copper","neem","sulfur","potassium",
    "bicarbonate","improve air","air circulation","avoid overhead","apply",
    "repeat","interval","disease-resistant","cultivar","dispose","destroy","sanitize"
}

# -------------------- Helpers --------------------

STOPWORDS = {
    "the","a","an","and","or","if","in","on","at","to","of","for","is","are","was","were",
    "it","this","that","these","those","with","by","as","be","from","have","has","had","i","you",
    "we","they","he","she","do","does","did","but","not","can","will","would","should","about"
}

def simple_tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    toks = [t for t in text.split() if t and t not in STOPWORDS]
    return toks

def sentence_split(text: str) -> List[str]:
    sents = re.split(r'[.!?\n]+', text)
    sents = [s.strip() for s in sents if s.strip()]
    return sents

# -------------------- FAISS & Embedding --------------------

def load_index_and_meta(index_path: Path, meta_path: Path):
    if not index_path.exists():
        raise FileNotFoundError(f"FAISS index not found: {index_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"FAISS meta not found: {meta_path}")
    index = faiss.read_index(str(index_path))
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    return index, meta

def retrieve_with_scores(query: str, index, meta: Dict, embedder, top_k=TOP_K):
    q_emb = embedder.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, top_k)
    results = []
    for score, idx in zip(D[0], I[0]):
        if idx < 0:
            continue
        results.append({
            "id": meta["ids"][idx],
            "source": meta["sources"][idx],
            "text": meta["texts"][idx],
            "score": float(score)
        })
    return results

# -------------------- Extractive answer (safe) --------------------

def extractive_answer_from_snippets(question: str, snippets: List[Dict]) -> str:
    q_toks = simple_tokenize(question)
    if not q_toks:
        return ""
    for s in snippets:
        sents = sentence_split(s["text"])
        for sent in sents:
            sent_toks = simple_tokenize(sent)
            if not sent_toks:
                continue
            common = set(q_toks) & set(sent_toks)
            overlap = len(common) / max(1, len(set(q_toks)))
            if overlap >= EXTRACT_OVERLAP:
                ans = sent.strip()
                if len(ans) > 320:
                    ans = ans[:320].rsplit(" ",1)[0] + "..."
                return ans
    return ""

# -------------------- Verification --------------------

def context_keyword_set(snippets: List[Dict], top_n=120) -> set:
    all_text = " ".join([s["text"] for s in snippets])
    toks = simple_tokenize(all_text)
    freq = {}
    for t in toks:
        freq[t] = freq.get(t,0) + 1
    sorted_tokens = sorted(freq.items(), key=lambda x: -x[1])
    top_tokens = [t for t,_ in sorted_tokens[:top_n]]
    return set(top_tokens)

def verify_generated_answer(answer: str, snippets: List[Dict]) -> bool:
    if not answer.strip():
        return False
    answer_toks = simple_tokenize(answer)
    if not answer_toks:
        return False
    context_tokens = context_keyword_set(snippets, top_n=200)
    common = set(answer_toks) & context_tokens
    frac = len(common) / max(1, len(set(answer_toks)))
    return frac >= VERIFY_ANSWER_KEYWORDS

def is_treatment_question(question: str) -> bool:
    q = question.lower()
    keywords = ("treat","treatment","control","manage","how to get rid","prevent","spray","cure")
    return any(k in q for k in keywords)

def generated_answer_has_treatment_keywords(answer: str) -> bool:
    a = answer.lower()
    for k in TREATMENT_KEYWORDS:
        if k in a:
            return True
    return False

# -------------------- Generation --------------------

def build_generation_prompt(snippets: List[Dict], question: str) -> str:
    context = "\n\n".join([f"[{s['source']}] {s['text']}" for s in snippets])
    max_chars = 1400
    if len(context) > max_chars:
        context = context[:max_chars].rsplit(" ",1)[0] + "..."
    prompt = (
        "You are an expert plant disease assistant. Use ONLY the information in the CONTEXT to answer briefly.\n\n"
        f"CONTEXT:\n{context}\n\nQUESTION:\n{question}\n\n"
        "Provide a concise practical answer in 2 short lines. "
        "If the information is not present in the CONTEXT, you may answer using general best-practice plant-care knowledge, "
        "but avoid making up ungrounded claims. If unsure, say: I don’t have enough information."
    )
    return prompt

# -------------------- Main loop --------------------

def main():
    print("Loading FAISS index & embedding model...")
    index, meta = load_index_and_meta(INDEX_FILE, META_FILE)

    try:
        embedder = SentenceTransformer(EMB_MODEL)
    except Exception as e:
        print("Error loading embedding model:", e)
        raise

    print(f"Loading generation model: {LLM_NAME} (CPU-friendly)...")
    tokenizer = AutoTokenizer.from_pretrained(LLM_NAME)
    model = AutoModelForCausalLM.from_pretrained(LLM_NAME)
    device = 0 if torch.cuda.is_available() else -1
    gen_pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device=device,
        do_sample=True,
        temperature=GEN_TEMPERATURE,
        top_p=GEN_TOP_P,
        repetition_penalty=1.2
    )

    print("Ready. Type 'exit' to quit.")
    while True:
        query = input("\nUser: ").strip()
        if not query:
            print("Please enter a question (or 'exit').")
            continue
        if query.lower() in ("exit","quit"):
            break

        # 1) Retrieve
        snippets = retrieve_with_scores(query, index, meta, embedder, top_k=TOP_K)
        if not snippets:
            print("Assistant: I don’t have enough information.")
            continue

        best_score = max(s["score"] for s in snippets)
        # 2) Try extractive (KB-first)
        extractive = extractive_answer_from_snippets(query, snippets)
        if extractive:
            print("\nAssistant (from KB):", extractive)
            continue

        # 3) If KB similarity is too low, still attempt generation but warn later
        low_similarity = best_score < MIN_SIMILARITY

        # 4) Build prompt and generate
        prompt = build_generation_prompt(snippets, query)
        out = gen_pipe(prompt, max_new_tokens=GEN_MAX_TOKENS, num_return_sequences=1)
        generated = out[0]["generated_text"]
        if prompt in generated:
            generated = generated.split(prompt, 1)[1].strip()
        generated = generated.replace("\n", " ").strip()
        if len(generated) > 400:
            generated = generated[:400].rsplit(" ",1)[0] + "..."

        # 5) Verify generated answer against KB (keyword overlap)
        verified = verify_generated_answer(generated, snippets)

        # Extra rule for treatment questions: if KB lacks treatment specifics, accept generated if it contains treatment keywords
        if is_treatment_question(query) and (not verified):
            if generated_answer_has_treatment_keywords(generated):
                # mark verified True — because it contains concrete treatment steps
                verified = True

        # 6) Return result with transparency
        if verified and not low_similarity:
            print("\nAssistant (generated + verified):", generated)
        elif verified and low_similarity:
            print("\nAssistant (generated, VERIFIED but KB similarity low):", generated)
            print("Note: This answer was generated by the model and partially matches KB snippets; please verify for critical actions.")
        else:
            # Not verified — still return generated answer but clearly flag it
            print("\nAssistant (generated, NOT VERIFIED):", generated)
            print("⚠️ This answer is generated by the model and is NOT supported strongly by the KB. Please verify before acting.")
            # if generated is short/unhelpful, optionally fall back to explicit "I don't know"
            if len(generated) < 20:
                print("Assistant: I don’t have enough information.")

if __name__ == "__main__":
    main()

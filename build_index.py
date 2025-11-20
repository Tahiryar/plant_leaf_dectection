# build_index.py
import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from pathlib import Path
import tqdm

KB_CHUNKS_FILE = Path("kb_chunks.txt")  # output of prepare_knowledge.py
EMB_MODEL = "all-MiniLM-L6-v2"
INDEX_FILE = Path("faiss_index.bin")
META_FILE = Path("faiss_meta.json")

def load_chunks(path):
    chunks = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t", 2)
            if len(parts) != 3:
                continue
            _id, source, text = parts
            chunks.append({"id": _id, "source": source, "text": text})
    return chunks

def main():
    chunks = load_chunks(KB_CHUNKS_FILE)
    print(f"Loaded {len(chunks)} chunks")
    model = SentenceTransformer(EMB_MODEL)
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True, batch_size=32)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # dot-product (use cosine if normalized)
    # normalize for cosine similarity
    faiss.normalize_L2(embeddings)
    index.add(embeddings)

    # save index
    faiss.write_index(index, str(INDEX_FILE))
    # save metadata mapping
    meta = {"ids": [c["id"] for c in chunks], "sources": [c["source"] for c in chunks], "texts": [c["text"] for c in chunks]}
    with META_FILE.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("Index and metadata saved.")

if __name__ == "__main__":
    main()

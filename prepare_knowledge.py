# prepare_knowledge.py
from pathlib import Path

SOURCE_FILE = Path("./disease_knowledge.txt")
OUT_FILE = Path("kb_chunks.txt")

CHUNK_SIZE = 500
OVERLAP = 100

def chunk_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    chunks = []
    start = 0
    text = text.replace("\r\n", "\n")
    while start < len(text):
        end = start + size
        chunk = text[start:end].strip()
        if len(chunk) > 40:
            chunks.append(chunk)
        start = end - overlap
        if start < 0:
            start = 0
    return chunks

def main():
    if not SOURCE_FILE.exists():
        print(f"ERROR: {SOURCE_FILE} not found.")
        return
    text = SOURCE_FILE.read_text(encoding="utf-8")
    chunks = chunk_text(text)
    with OUT_FILE.open("w", encoding="utf-8") as f:
        for i, c in enumerate(chunks):
            f.write(f"chunk_{i}\t{SOURCE_FILE.name}\t{c.replace('\n',' ')}\n")
    print(f"✅ Saved {len(chunks)} chunks to {OUT_FILE}")

if __name__ == "__main__":
    main()

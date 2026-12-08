import sys
from pathlib import Path
import chromadb
import ollama
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

MD_PATH = Path("markdown/sau_yonetmelik.md")
DB_PATH = "chroma_db"
COLLECTION = "sau_yonetmelik"
EMBED_MODEL = "qwen3-embedding"
MIN_LEN = 100

if not MD_PATH.exists():
    sys.exit("HATA: Markdown yok. Önce çalıştırın: python 01_convert.py")

# --- Chunking (02_chunk.py ile aynı) ---
text = MD_PATH.read_text(encoding="utf-8")
header_docs = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("##", "baslik")], strip_headers=False
).split_text(text)
all_chunks = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=150
).split_documents(header_docs)
chunks = [c for c in all_chunks if len(c.page_content.strip()) >= MIN_LEN]
print(f"Chunk sayısı: {len(chunks)}")

# --- Embedding (qwen3-embedding, Ollama üzerinden) ---
documents = [c.page_content for c in chunks]
try:
    response = ollama.embed(model=EMBED_MODEL, input=documents)
except ConnectionError:
    sys.exit("HATA: Ollama kapalı. Önce çalıştırın: brew services start ollama")
embeddings = response["embeddings"]
print(f"Vektör sayısı: {len(embeddings)}, boyut: {len(embeddings[0])}")

# --- ChromaDB'ye ingestion ---
client = chromadb.PersistentClient(path=DB_PATH)
try:
    client.delete_collection(COLLECTION)  # tekrar çalıştırınca çift kayıt olmasın
except Exception:
    pass
collection = client.create_collection(
    name=COLLECTION, metadata={"hnsw:space": "cosine"}
)

collection.add(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    documents=documents,
    embeddings=embeddings,
    metadatas=[{"baslik": c.metadata.get("baslik", "")} for c in chunks],
)
print(f"ChromaDB'ye yazılan kayıt: {collection.count()}")
import sys
import chromadb
import ollama

DB_PATH = "chroma_db"
COLLECTION = "sau_yonetmelik"
EMBED_MODEL = "qwen3-embedding"
LLM_MODEL = "llama3.2"
TOP_K = 3

client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_collection(COLLECTION)


def retrieve(question: str):
    # Query -> Embedding -> VectorDB
    q_emb = ollama.embed(model=EMBED_MODEL, input=question)["embeddings"][0]
    result = collection.query(query_embeddings=[q_emb], n_results=TOP_K)
    return result["documents"][0], result["metadatas"][0]


def generate(question: str, docs: list[str]) -> str:
    context = "\n\n".join(
        f"[Metin {i + 1}]\n{d}" for i, d in enumerate(docs)
    )
    prompt = (
        "Sen bir üniversite yönetmeliği asistanısın. Aşağıdaki metinler, "
        "soruyla en alakalıdan başlayarak sıralanmıştır (Metin 1 en alakalıdır).\n"
        "Kurallar:\n"
        "- Sadece soruyla doğrudan ilgili maddeyi kullan, diğer maddeleri yok say.\n"
        "- Sayıları ve şartları metindeki gibi aynen aktar.\n"
        "- Cevabı kısa ve net Türkçe yaz.\n"
        "- Cevap metinlerde yoksa sadece 'Yönetmelikte bu bilgi bulunamadı' yaz.\n\n"
        f"{context}\n\n"
        f"SORU: {question}\n\nCEVAP:"
    )
    resp = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.1},
    )
    return resp["message"]["content"]


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Danışmanın görevleri nelerdir?"
    print(f"SORU: {q}")

    docs, metas = retrieve(q)
    print("\n--- Getirilen chunk'lar ---")
    for i, (m, d) in enumerate(zip(metas, docs), 1):
        print(f"{i}. [{m.get('baslik', '')}] {d[:100].replace(chr(10), ' ')}...")

    print("\n--- Cevap ---")
    print(generate(q, docs))
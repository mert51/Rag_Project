import re
import sys

import chromadb
import ollama

DB_PATH = "chroma_db"
COLLECTION = "sau_yonetmelik"
EMBED_MODEL = "qwen3-embedding"
LLM_MODEL = "llama3.2"
TOP_K = 3
SOURCE_FILE = "pdfs/sau_yonetmelik.pdf"
NOT_FOUND = "Bilmiyorum: bu bilgi yönetmelikte bulunamadı."

try:
    collection = chromadb.PersistentClient(path=DB_PATH).get_collection(COLLECTION)
except Exception:
    sys.exit("HATA: VectorDB yok. Önce sırayla çalıştırın: python 01_convert.py, python 03_ingest.py")


def retrieve(question: str):
    # Query -> Embedding -> VectorDB
    q_emb = ollama.embed(model=EMBED_MODEL, input=question)["embeddings"][0]
    r = collection.query(query_embeddings=[q_emb], n_results=TOP_K)
    return r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0]


ARTICLE_RE = re.compile(r"(?:(?:GEÇİCİ|Geçici)\s+)?(?:MADDE|Madde)\s+\d+(?=\s*-)")


def onceki_madde(chunk_id: str):
    """Madde başlığı olmayan chunk için, kendinden önceki chunk'larda en son görülen maddeyi bul."""
    n = int(chunk_id.split("_")[1])
    for k in range(1, 6):
        if n - k < 0:
            break
        prev = collection.get(ids=[f"chunk_{n - k}"])["documents"]
        found = ARTICLE_RE.findall(prev[0]) if prev else []
        if found:
            return found[-1]
    return None


def madde_no(chunk_id: str, text: str) -> str:
    lines = text.lstrip().split("\n")
    while lines and lines[0].startswith("#") and not ARTICLE_RE.search(lines[0]):
        lines.pop(0)                         # madde başlığı olmayan baştaki başlık satırlarını at
    body = "\n".join(lines).lstrip()
    found = list(dict.fromkeys(ARTICLE_RE.findall(body)))
    first = ARTICLE_RE.search(body)
    if first and first.start() < 60:        # chunk bir madde başlığıyla başlıyor
        return ", ".join(found)
    prev = onceki_madde(chunk_id)           # chunk maddenin ortasından başlıyor
    labels = ([f"{prev} (devamı)"] if prev else []) + found
    return ", ".join(labels) if labels else "madde no bulunamadı"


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
        f"- Cevap metinlerde yoksa veya emin değilsen sadece '{NOT_FOUND}' yaz.\n\n"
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

    try:
        ids, docs, metas, dists = retrieve(q)
        answer = generate(q, docs).strip()
    except ConnectionError:
        sys.exit("HATA: Ollama kapalı. Önce çalıştırın: brew services start ollama")

    print("\n--- Cevap ---")
    print(answer)

    if "bilmiyorum" in answer.lower():
        print("\n(Kaynak gösterilmedi: cevap yönetmelikte bulunamadı.)")
    else:
        print(f"\nReferans (en yakın eşleşme): {madde_no(ids[0], docs[0])}")
        print("\n--- Kaynaklar ---")
        for i in range(len(docs)):
            print(f"[{i + 1}] {madde_no(ids[i], docs[i])} | {metas[i].get('baslik', '')[:70]}")
            print(f"    Dosya: {SOURCE_FILE} | Parça: {ids[i]} | Mesafe: {dists[i]:.3f}")
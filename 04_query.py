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


# "MADDE 21 -", "MADDE 1 –", "MADDE 8-" gibi madde başlıkları (tire, uzun tire, boşluksuz)
ARTICLE_RE = re.compile(r"(?:(?:GEÇİCİ|Geçici)\s+)?(?:MADDE|Madde)\s+\d+(?=\s*[-–—])")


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


# --- Terim doğrulama -------------------------------------------------------
# Vektör araması "3 ders sınavı" gibi metinde olmayan bir kavramı en yakın kavrama
# ("tek ders sınavı") eşler ve küçük model bunu uydurarak cevaplar. Bunu önlemek için:
# soruda "sayı + kelime" kalıbı (örn. "3 ders") varsa, bu kalıp getirilen metinlerde de
# geçmek zorundadır (3 = üç, "dört (4) yıllık" gibi yazımlar da kabul edilir).
NUM_WORDS = {"2": "iki", "3": "üç", "4": "dört", "5": "beş", "6": "altı", "7": "yedi", "8": "sekiz", "9": "dokuz"}
WORD_NUMS = {v: k for k, v in NUM_WORDS.items()}


def tr_lower(s: str) -> str:
    return s.replace("İ", "i").replace("I", "ı").lower()


def terim_dogrula(question: str, docs: list[str]):
    """Soruda metinde geçmeyen 'sayı + kelime' kalıbı varsa onu döndürür, yoksa None."""
    q = tr_lower(question)
    text = re.sub(r"\s+", " ", tr_lower(" ".join(docs)))
    pairs = re.findall(r"(?<![\w.,])(\d+|iki|üç|dört|beş|altı|yedi|sekiz|dokuz)\s+([a-zçğıöşü]{3,})", q)
    for num, word in pairs:
        forms = {num, NUM_WORDS.get(num, num), WORD_NUMS.get(num, num)}
        stem = re.escape(word[:4])
        if not any(re.search(rf"(?<![\w.,(]){re.escape(f)}(?:\s*\(\w+\))?\s+{stem}", text) for f in forms):
            return f"{num} {word}"
    return None


def en_uygun_kaynak(answer: str, docs: list[str]) -> int:
    """Cevaptaki (5+ harfli) kelimelerin hangi chunk'ta en çok geçtiğini bulur (eşitlikte ilk chunk)."""
    words = set(re.findall(r"\w{5,}", tr_lower(answer)))
    if not words:
        return 0
    texts = [tr_lower(d) for d in docs]
    scores = [sum(1 for w in words if w in t) for t in texts]
    return scores.index(max(scores))


def generate(question: str, docs: list[str]) -> str:
    context = "\n\n---\n\n".join(docs)
    prompt = (
        "Sen bir üniversite yönetmeliği asistanısın. Aşağıdaki metinler soruyla "
        "en alakalıdan başlayarak sıralanmıştır (ilk metin en alakalıdır).\n"
        "Kurallar:\n"
        "- Sadece verilen metinlere dayanarak kısa ve net Türkçe cevap ver.\n"
        "- Sadece soruyla doğrudan ilgili maddeyi kullan.\n"
        "- Sayıları ve şartları metindeki gibi aynen aktar.\n"
        f"- Cevap metinlerde açıkça yazmıyorsa sadece '{NOT_FOUND}' yaz.\n\n"
        f"METİNLER:\n{context}\n\n"
        f"SORU: {question}\n\n"
        "Hatırlatma: Soruda geçen kavram metinlerde aynen geçmiyorsa, benzer başka bir "
        f"kavramla cevaplama; sadece '{NOT_FOUND}' yaz.\n"
        "CEVAP:"
    )
    resp = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={
            "temperature": 0.1,
            "num_ctx": 8192,        # bağlam penceresi: 3 chunk + prompt sığsın
            "num_predict": 400,     # cevap uzunluğu sınırı (sonsuz döngüyü keser)
            "repeat_penalty": 1.1,  # tekrarı cezalandırır
        },
    )
    return resp["message"]["content"]


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Danışmanın görevleri nelerdir?"
    print(f"SORU: {q}")

    try:
        ids, docs, metas, dists = retrieve(q)
        eksik = terim_dogrula(q, docs)
        answer = NOT_FOUND if eksik else generate(q, docs).strip()

    except ConnectionError:
        sys.exit("HATA: Ollama kapalı. Önce çalıştırın: brew services start ollama")

    print("\n--- Cevap ---")
    print(answer)

    if eksik:
        print(f"\n(Kaynak gösterilmedi: sorudaki '{eksik}' ifadesi getirilen metinlerde geçmiyor, LLM çağrılmadı.)")
    elif "bilmiyorum" in answer.lower():
        print("\n(Kaynak gösterilmedi: cevap yönetmelikte bulunamadı.)")
    else:
        best = en_uygun_kaynak(answer, docs)
        print(f"\nReferans (cevabın en çok eşleştiği metin): {madde_no(ids[best], docs[best])}")
        print("\n--- Kaynaklar ---")
        for i in range(len(docs)):
            print(f"[{i + 1}] {madde_no(ids[i], docs[i])} | {metas[i].get('baslik', '')[:70]}")

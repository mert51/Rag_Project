 # SWE 307 Big Data – Project 4: RAG-AI Platform with Vector DB

A Retrieval-Augmented Generation (RAG) system that answers questions about the
**Sakarya University Associate and Undergraduate Education, Teaching and Examination Regulation**
(`SAU-EğitimÖğretimYönetmeliği.pdf`) using only local, open-source tools.

> **Due date:** 10.12.2026 (Thursday), in class.

---

## 1. What does this project do? (30-second version)

A normal LLM (Llama 3.2) has never read the SAU regulation, so it cannot answer
questions about it reliably. RAG fixes this in two phases:

1. **Ingestion (done once):** Read the PDF, cut it into small pieces, turn every piece into a
   vector (a list of numbers that represents its meaning) and store the vectors in a vector database.
2. **Query (done for every question):** Turn the question into a vector, find the pieces whose
   vectors are closest, and give **only those pieces** to Llama 3.2 so it writes an answer
   based on the real regulation text.

This is exactly the architecture in **Figure 1** of the project description.

---

## 2. What the instructor asked for vs. what we built

| # | Requirement (from project description) | Our implementation | File |
|---|---|---|---|
| 1 | Use `SAU-EğitimÖğretimYönetmeliği.pdf` | Downloaded and stored as `pdfs/sau_yonetmelik.pdf` (12 pages) | `pdfs/` |
| 2 | Conversion: **Docling** (IBM), PDF → Markdown | `DocumentConverter` → `export_to_markdown()` | `01_convert.py` |
| 3 | Chunking: **LangChain** or LlamaIndex | LangChain `MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter` | `02_chunk.py` |
| 4 | Embedding: **qwen3-embedding** | `ollama.embed(model="qwen3-embedding")` for chunks **and** queries | `03_ingest.py`, `04_query.py` |
| 5 | VectorDB: **ChromaDB** | `chromadb.PersistentClient`, collection `sau_yonetmelik`, cosine distance | `03_ingest.py`, `04_query.py` |
| 6 | LLM server: **Ollama** | Local Ollama server (`localhost:11434`) | – |
| 7 | LLM model: **Llama 3.2** | `ollama.chat(model="llama3.2")` | `04_query.py` |

> Note: the project text writes "qwen3-embeddings" (with an "s"). The real model name in
> Ollama is `qwen3-embedding` (no "s"). It is the same model family the instructor means.

Nothing outside this list was added (no web UI, no extra frameworks, no LlamaIndex).

---

## 3. Architecture (Figure 1 mapped to files)

```
INGESTION  (run once)
─────────────────────────────────────────────────────────────────────────────
 pdfs/sau_yonetmelik.pdf
        │
        ▼
 ┌──────────────┐   markdown/sau_yonetmelik.md   ┌──────────────┐
 │ 01_convert.py│ ─────────────────────────────▶ │ 02_chunk.py  │
 │  (Docling)   │         (42,111 chars)         │ (LangChain)  │
 └──────────────┘                                └──────┬───────┘
                                                        │ 71 chunks
                                                        ▼
                                                 ┌──────────────┐   71 vectors    ┌────────────┐
                                                 │ 03_ingest.py │ ──────────────▶ │  ChromaDB  │
                                                 │ qwen3-embed. │   (4096 dims)   │ chroma_db/ │
                                                 └──────────────┘                 └─────┬──────┘
                                                                                        │
QUERY  (run for every question)                                                         │
─────────────────────────────────────────────────────────────────────────────           │
 "Question" ─▶ qwen3-embedding ─▶ query vector ─▶ nearest-neighbour search ◀───────────┘
                                                         │ top 3 chunks
                                                         ▼
                                                  Llama 3.2 (Ollama)
                                                         │
                                                         ▼
                                                     Response
                                   (all of the QUERY part is in 04_query.py)
```

---

## 4. Project directory

```
rag-project/
├── venv/                         Python 3.11 virtual environment
├── pdfs/
│   └── sau_yonetmelik.pdf        INPUT  (Figure 1: "PDF Files")
├── markdown/
│   └── sau_yonetmelik.md         OUTPUT of 01 / INPUT of 02 and 03
├── chroma_db/                    OUTPUT of 03 / INPUT of 04 (the vector database on disk)
├── 01_convert.py                 Block "Conversion"
├── 02_chunk.py                   Block "Chunking" (inspection / tuning of the chunker)
├── 03_ingest.py                  Blocks "Embedding" + "Vectorization & ingestion"
└── 04_query.py                   Blocks "Query → Embedding → VectorDB → LLM → Response"
```

**The idea:** every stage writes its result to disk (or to the database), and the next stage
reads it. That is why each hand-over between stages can be **proved** by looking at a file.

---

## 5. Setup (macOS)

```bash
# 1) Ollama server and models
brew install ollama
brew services start ollama
ollama pull llama3.2
ollama pull qwen3-embedding

# 2) Python environment (Python 3.11; 3.15 is too new for Docling/ChromaDB)
cd ~/Desktop/BIG_DATA/rag-project
/opt/homebrew/bin/python3.11 -m venv venv
source venv/bin/activate
pip install docling langchain-text-splitters chromadb ollama
```

Check that everything is alive:

```bash
curl http://localhost:11434        # → Ollama is running
ollama list                        # → llama3.2 and qwen3-embedding listed
python -c "import docling, chromadb, ollama, langchain_text_splitters; print('OK')"
```

## 6. How to run

```bash
cd ~/Desktop/BIG_DATA/rag-project
source venv/bin/activate

python 01_convert.py                          # PDF  → Markdown
python 02_chunk.py                            # Markdown → chunks (inspection)
python 03_ingest.py                           # chunks → vectors → ChromaDB
python 04_query.py "Danışmanın görevleri nelerdir?"   # ask a question
```

Ollama must be running for steps 03 and 04.

---

## 7. Stage-by-stage explanation, code logic and proof

### Stage 1 – `01_convert.py`: PDF → Markdown (Docling)

**Why?** A PDF is a visual format: text is placed by coordinates, so there is no real
"paragraph", "heading" or "table" structure. LLM pipelines need clean text. Docling (IBM)
analyses the page layout and rebuilds the structure as Markdown (`##` headings, `-` lists, tables).

**How the code works**

```python
converter = DocumentConverter()                       # loads Docling's layout/table models
result = converter.convert("pdfs/sau_yonetmelik.pdf") # parses the PDF
markdown_text = result.document.export_to_markdown()  # structure → Markdown string
Path("markdown/sau_yonetmelik.md").write_text(markdown_text, encoding="utf-8")
```

**Key point:** the Markdown is saved to a file. This is the "hand-over" to Stage 2.

**Proof that it works**

```bash
python 01_convert.py
ls -lh markdown/                                  # file exists, not empty
head -40 markdown/sau_yonetmelik.md               # headings (##) and MADDE lines are readable
grep -c "MADDE" markdown/sau_yonetmelik.md        # number of lines mentioning an article
```

Our result: 42,111 characters; Turkish characters intact; `## Amaç ve kapsam`,
`MADDE 1 - (1) ...` structure preserved.

**Known imperfection:** Docling sometimes marks a normal line as a heading
(e.g. `## MADDE 3 - (1) Bu Yönetmelikte yer alan;`). It does not hurt answers, because the text
itself is still correct.

---

### Stage 2 – `02_chunk.py`: Markdown → chunks (LangChain)

**Why?** (a) An embedding model and an LLM context are limited; (b) one vector for a whole
42,000-character document would be too "blurry" to match a specific question. Small,
focused chunks give precise search results.

**How the code works – two-level splitting**

```python
# Level 1: split at Markdown "##" headings -> keeps an article together,
#          and stores the heading in metadata["baslik"]
header_docs = MarkdownHeaderTextSplitter(headers_to_split_on=[("##", "baslik")],
                                         strip_headers=False).split_text(text)

# Level 2: if a part is longer than 1000 chars, cut it further, with 150 chars overlap
all_chunks = RecursiveCharacterTextSplitter(chunk_size=1000,
                                            chunk_overlap=150).split_documents(header_docs)

# Cleanup: drop chunks shorter than 100 chars (they are just heading lines)
chunks = [c for c in all_chunks if len(c.page_content.strip()) >= 100]
```

| Parameter | Value | Reason |
|---|---|---|
| `chunk_size` | 1000 | Big enough for a full article, small enough for precise matching |
| `chunk_overlap` | 150 | A sentence cut at a boundary still appears in the neighbouring chunk |
| `MIN_LEN` | 100 | Removes heading-only chunks such as `## Tanımlar` that carry no meaning |
| header split on `##` | – | Regulation is organised by articles/headings |

**Proof that it works (and that it really reads Stage 1's output)**

```bash
python 02_chunk.py
```

Our result:

```
Başlık bazlı parça sayısı: 51      ← parts after heading split
Ham chunk sayısı: 84               ← after size split
Elenen kısa chunk: 13              ← all of them heading lines (printed in the "Elenenler" list)
Nihai chunk sayısı: 71             ← final chunks
En kısa: 107, en uzun: 998, ortalama: 618
```

Proof points: (1) the script's only input is `markdown/sau_yonetmelik.md`; (2) the longest
chunk (998) respects the 1000 limit; (3) the printed sample chunks start with
`## Başlık` / `MADDE n` and have `metadata: {'baslik': ...}`.

---

### Stage 3 – `03_ingest.py`: chunks → vectors → ChromaDB

**Why?** Computers cannot compare meaning in text directly. An embedding model converts text
into a vector so that **texts with similar meaning have vectors that are close together**.
The vector database stores these vectors and can quickly find the closest ones.

**How the code works**

```python
# (a) Same chunking as Stage 2 (re-run inside this file so the script is standalone)

# (b) Embedding: one call, 71 texts -> 71 vectors
embeddings = ollama.embed(model="qwen3-embedding", input=documents)["embeddings"]

# (c) Ingestion into ChromaDB
client = chromadb.PersistentClient(path="chroma_db")          # saved on disk
client.delete_collection(...)                                  # so re-running does not duplicate
collection = client.create_collection("sau_yonetmelik",
                                      metadata={"hnsw:space": "cosine"})
collection.add(ids=[...], documents=documents,
               embeddings=embeddings, metadatas=[{"baslik": ...}, ...])
```

What is stored per record:

| Field | Content |
|---|---|
| `id` | `chunk_0 … chunk_70` |
| `document` | the original chunk text (needed later to give to the LLM) |
| `embedding` | 4096 numbers produced by qwen3-embedding |
| `metadata` | `{"baslik": "<section title>"}` |

`"hnsw:space": "cosine"` means "closeness" = cosine similarity, the standard measure for text embeddings.

**Proof that it works**

```bash
python 03_ingest.py
```

Our result:

```
Chunk sayısı: 71                  ← same 71 as Stage 2  (proves 02 → 03 hand-over)
Vektör sayısı: 71, boyut: 4096    ← one vector per chunk
ChromaDB'ye yazılan kayıt: 71     ← all stored
```

Look inside the database (inspection only, not part of the project code):

```bash
python -c "import chromadb; c=chromadb.PersistentClient(path='chroma_db').get_collection('sau_yonetmelik'); r=c.get(limit=1, include=['documents','embeddings','metadatas']); print('count:', c.count()); print('metadata:', r['metadatas'][0]); print('text:', r['documents'][0][:150]); print('vector length:', len(r['embeddings'][0]))"
```

This shows count 71, a real chunk, its metadata and a vector of length 4096.

---

### Stage 4 – `04_query.py`: Query → Embedding → VectorDB → LLM → Response

**Why?** This is the "R" and "G" of RAG: **R**etrieve the right text, **G**enerate an answer from it.

**How the code works**

```python
# 1) Query -> Embedding  (SAME model as ingestion, otherwise vectors are not comparable)
q_emb = ollama.embed(model="qwen3-embedding", input=question)["embeddings"][0]

# 2) VectorDB search: the 3 chunks with the closest vectors
result = collection.query(query_embeddings=[q_emb], n_results=3)

# 3) Build a prompt: rules + the 3 chunks (ranked) + the question
# 4) LLM: Llama 3.2 answers with temperature 0.1 (low = less invention)
ollama.chat(model="llama3.2", messages=[...], options={"temperature": 0.1})
```

Important design choices in the prompt (`generate()`):

| Choice | Purpose |
|---|---|
| Chunks labelled `[Metin 1]`, `[Metin 2]`… ranked by relevance | Tells the small model which text is most relevant |
| "Use only the directly related article" | Avoids mixing two articles that contain the same number (e.g. 3.00) |
| "Copy numbers and conditions exactly" | Reduces wrong numbers |
| "If not in the text, answer *Yönetmelikte bu bilgi bulunamadı*" | Prevents hallucination |
| `temperature: 0.1` | More deterministic, less creative |
| `TOP_K = 3` | Enough context, not so much that the 3B model gets confused |

**Proof that it works** – the script prints the retrieved chunks *before* the answer, so
you can see that the answer is grounded in them:

```bash
python 04_query.py "Danışmanın görevleri nelerdir? a ve b maddelerini yaz"
python 04_query.py "Onur öğrencisi olmak için not ortalaması kaç olmalı?"
python 04_query.py "Mazeret sınavı kim tarafından düzenlenir?"
python 04_query.py "Yemekhane saat kaçta açılır?"        # NOT in the regulation
```

---

## 8. How to prove each hand-over (demo script)

| Hand-over | Claim | Evidence to show |
|---|---|---|
| **PDF → 01** | Docling reads the real PDF | `file pdfs/sau_yonetmelik.pdf` says *PDF document, 12 pages*; `01_convert.py` prints "Dönüştürme tamam" |
| **01 → 02** | Chunker consumes Docling's Markdown | `ls -lh markdown/` shows the file; `02_chunk.py` reads exactly this path; output "51 → 84 → 71 chunks" |
| **02 → 03** | Same chunks are vectorised | Both print **71 chunks**; 03 prints **71 vectors, 4096 dims**, **71 records** |
| **03 → 04** | Query uses the stored vectors, no re-embedding of the document | `chroma_db/` folder exists; `04_query.py` only opens it (`PersistentClient` + `get_collection`); inspection one-liner shows count 71 |
| **04 end-to-end** | The answer comes from the regulation | Printed "Getirilen chunk'lar" list contains the article that holds the answer |
| **Same model on both sides** | Fair comparison of vectors | `grep EMBED_MODEL 03_ingest.py 04_query.py` → both `"qwen3-embedding"` |
| **No hallucination** | Out-of-scope question is refused | "Yemekhane saat kaçta açılır?" → *Yönetmelikte bu bilgi bulunamadı.* |

**Suggested 5-minute live demo order**

1. Show Figure 1, then the table in section 2.
2. `ls pdfs markdown chroma_db` – three artifacts of the pipeline.
3. `head -30 markdown/sau_yonetmelik.md` – Docling's output.
4. `python 02_chunk.py` – chunk statistics and sample chunks.
5. `python 03_ingest.py` – 71 → 71 → 71.
6. `python 04_query.py "..."` with 2 in-scope questions and 1 out-of-scope question.

---

## 9. Test results

| Question | Retrieval | Answer | Verdict |
|---|---|---|---|
| Danışmanın görevleri nelerdir? a ve b maddelerini yaz | Danışmanlık (MADDE 6) ranked 1st | Both (a) and (b) listed | ✅ |
| Onur öğrencisi olmak için not ortalaması kaç olmalı? | MADDE 21 ranked 1st | 3.00–3.49 honour, ≥3.50 high honour | ✅ |
| Mazeret sınavı kim tarafından düzenlenir? | MADDE 18 ranked 1st | "Senato tarafından düzenlenir." | ✅ |
| Üst sınıftan ders almak için genel not ortalaması kaç olmalı? | "Kayıt yenileme ve derse yazılma" ranked 1st | "3.00 ve üzeri olmalı." | ✅ |
| Yemekhane saat kaçta açılır? (not in the regulation) | Irrelevant articles (Yürürlük, Yürütme) | "Yönetmelikte bu bilgi bulunamadı." | ✅ no hallucination |
| Mazeret sınavı nedir? (vague) | MADDE 18 ranked 1st | Shallow / imprecise | ⚠️ model limit |

## 10. Limitations (honest notes)

- **Llama 3.2 is a small (3B) model.** With vague questions it can be shallow or mix details.
  Retrieval is correct; the weakness is in generation. Specific questions work well.
- **Vector search always returns something.** For out-of-scope questions it returns the
  "closest" but irrelevant chunks; the prompt rule is what stops the model from inventing an answer.
- **Docling heading noise.** Some lines are marked as `##` headings, so the `baslik`
  metadata is sometimes a whole sentence. The chunk text is still correct.
- **Tables** (grade table) are converted to Markdown tables and can show up as low-value chunks.
- `03_ingest.py` repeats the chunking code of `02_chunk.py` so that it can run on its own.
  `02_chunk.py` is therefore used for inspecting/tuning the chunker.

## 11. What is this project useful for?

| Use case | Explanation |
|---|---|
| **Answers from private/current documents** | LLMs do not know your regulation; RAG injects the real text at question time. |
| **Less hallucination** | The model is told to answer only from retrieved text and to say "not found" otherwise. |
| **No retraining** | New regulation version = re-run `01` and `03`; the model itself is not changed. |
| **Privacy and cost** | Everything runs locally with Ollama: no data leaves the computer, no API fees. |
| **Transparent sources** | We can show which chunks the answer was based on. |
| **Real-world pattern** | The same pipeline is used for campus assistants, legal/contract search, company knowledge bases. |

## 12. How this relates to Big Data (course context)

Documents are **unstructured data**. The pipeline converts it to structured chunks,
**high-dimensional vectors** (71 × 4096 numbers) and indexes them in a vector database (HNSW index)
for fast similarity search. With thousands of PDFs the same stages (extract → chunk → embed →
ingest) scale out, which is the typical big-data ingestion pattern: **extract – transform – load (ETL)**.

## 13. Compliance checklist (instructor's requirements)

- [x] Input: `SAU-EğitimÖğretimYönetmeliği.pdf`
- [x] Conversion with **Docling** (IBM), PDF → Markdown
- [x] Chunking with **LangChain**
- [x] Embedding with **qwen3-embedding** (documents and queries)
- [x] Vector database: **ChromaDB**
- [x] LLM server: **Ollama**
- [x] LLM model: **Llama 3.2**
- [x] Pipeline = extraction → chunking → embedding → ingestion (upper row of Figure 1)
- [x] Query → embedding → VectorDB → LLM → response (lower row of Figure 1)
- [x] No additional technology outside the specification

## 14. Likely questions in class (short answers)

| Question | Answer |
|---|---|
| Why Markdown and not plain text? | It keeps headings/lists/tables, which lets us chunk by structure. |
| Why chunk at all? | Precise retrieval and model input limits. |
| Why overlap? | So information on a chunk boundary is not lost. |
| Why the same embedding model for query and documents? | Vectors from different models live in different spaces and cannot be compared. |
| Why cosine distance? | It compares direction (meaning), not length. |
| Why is the vector size 4096? | It is the output dimension of the qwen3-embedding model pulled by Ollama. |
| Does Llama see the whole PDF? | No, only the 3 most relevant chunks. |
| What if the answer is not in the PDF? | The prompt forces "Yönetmelikte bu bilgi bulunamadı." |
| Why is the database persistent? | Ingestion is done once; queries reuse it. |
| What would you improve? | Bigger LLM, re-ranking, better table handling, answer with source article numbers. |

## 15. Troubleshooting

| Problem | Fix |
|---|---|
| `Failed to connect to Ollama` | `brew services start ollama`, then `curl http://localhost:11434` |
| `ModuleNotFoundError` | `source venv/bin/activate` (terminal must show `(venv)`) |
| `Collection ... does not exist` in 04 | Run `python 03_ingest.py` first |
| First Docling run is slow | It downloads its models once; later runs are fast |
| Wrong interpreter in IntelliJ | Select `rag-project/venv/bin/python` (Python 3.11) as SDK |

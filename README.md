# SWE 307 Big Data – Project 4: RAG-AI Platform with Vector DB

A Retrieval-Augmented Generation (RAG) system that answers questions about the
**Sakarya University Associate and Undergraduate Education, Teaching and Examination Regulation –
Implementation Principles (Uygulama Esasları)**, a 17-page PDF
(`SAU-EğitimÖğretimYönetmeliği.pdf`), using only local, open-source tools.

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
| 1 | Use `SAU-EğitimÖğretimYönetmeliği.pdf` | Downloaded and stored as `pdfs/sau_yonetmelik.pdf` (17 pages) | `pdfs/` |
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
 │  (Docling)   │           (Markdown)           │ (LangChain)  │
 └──────────────┘                                └──────┬───────┘
                                                        │ 88 chunks
                                                        ▼
                                                 ┌──────────────┐   88 vectors    ┌────────────┐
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
├── pdfs/
│   └── sau_yonetmelik.pdf        INPUT  (Figure 1: "PDF Files")
├── markdown/
│   └── sau_yonetmelik.md         OUTPUT of 01 / INPUT of 02 and 03
├── chroma_db/                    OUTPUT of 03 / INPUT of 04 (the vector database on disk)
├── environment.yml               Conda environment definition (Python 3.11 + 4 pip packages)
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

# 2) Conda environment (Python 3.11; the newest Python 3.14/3.15 is too new for Docling/ChromaDB)
#    --- Option A (fastest): build it from environment.yml ---
#    conda env create -f environment.yml
#    conda activate rag-project
#    (then skip to Section 6)
#
#    --- Option B: step by step ---
brew install --cask miniconda
conda init zsh                      # then close and re-open the terminal
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
conda create -n rag-project python=3.11 -y
conda activate rag-project

# 3) Python packages (installed with pip inside the conda environment)
cd ~/Desktop/BIG_DATA/rag-project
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
conda activate rag-project          # prompt must show (rag-project)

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

Our result: Turkish characters intact; `##` headings (e.g. `## Tek ders sınavı`) and the
`MADDE n – (1) ...` structure are preserved. Note: this PDF writes article headings with an
en dash (`–`), some with a plain hyphen, so the article regex accepts `-`, `–` and `—`.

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
Başlık bazlı parça sayısı: 53      ← parts after heading split
Ham chunk sayısı: 96               ← after size split
Elenen kısa chunk: 8               ← too short to be useful (printed in the "Elenenler" list)
Nihai chunk sayısı: 88             ← final chunks
En kısa: 101, en uzun: 998, ortalama: 638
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

# (b) Embedding: one call, 88 texts -> 88 vectors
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
Chunk sayısı: 88                  ← same 88 as Stage 2  (proves 02 → 03 hand-over)
Vektör sayısı: 88, boyut: 4096    ← one vector per chunk
ChromaDB'ye yazılan kayıt: 88     ← all stored
```

Look inside the database (inspection only, not part of the project code):

```bash
python -c "import chromadb; c=chromadb.PersistentClient(path='chroma_db').get_collection('sau_yonetmelik'); r=c.get(limit=1, include=['documents','embeddings','metadatas']); print('count:', c.count()); print('metadata:', r['metadatas'][0]); print('text:', r['documents'][0][:150]); print('vector length:', len(r['embeddings'][0]))"
```

This shows count 88, a real chunk, its metadata and a vector of length 4096.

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
# 4) LLM: Llama 3.2 answers with temperature 0.1 (low = less invention),
#    num_predict=400 (stops endless repetition), repeat_penalty=1.1, num_ctx=8192
ollama.chat(model="llama3.2", messages=[...], options={...})
```

Important design choices in the prompt (`generate()`):

| Choice | Purpose |
|---|---|
| Chunks separated by `---`, ranked by relevance (first = most relevant) | Tells the small model which text is most relevant; no `[Metin n]` labels (the model started answering "Metin 24'de…") |
| "Use only the directly related article" | Avoids mixing two articles that contain the same number (e.g. 3.00) |
| "Copy numbers and conditions exactly" | Reduces wrong numbers |
| "If not in the text, answer only *Bilmiyorum: bu bilgi yönetmelikte bulunamadı.*" | Prevents hallucination; the code then skips the source list |
| `temperature: 0.1` | More deterministic, less creative |
| `num_predict: 400`, `repeat_penalty: 1.1` | Without them the model once repeated one sentence hundreds of times |
| Reminder after the question: "if the concept is not in the texts, do not answer with a similar concept" | Reduces answers about a *similar* term |
| `TOP_K = 3` | Enough context, not so much that the 3B model gets confused |

**Extra output (not required by the specification):** after the answer, the script prints
a reference and a source list built by the code from the chunks that were retrieved:

```
Referans (cevabın en çok eşleştiği metin): MADDE 24

--- Kaynaklar ---
[1] MADDE 24 | Onur, yüksek onur öğrencileri ve yüzde ona giren öğrenciler
    Dosya: pdfs/sau_yonetmelik.pdf | Parça: chunk_59 | Mesafe: 0.404
```

| Field | Where it comes from |
|---|---|
| `Referans` | The retrieved chunk that shares the most words with the answer (a heuristic; falls back to the closest chunk when the answer is very short) |
| `MADDE n` | Regex on the chunk text. If the chunk starts in the middle of an article, the previous chunks are checked and it is shown as `MADDE n (devamı)` |
| Title | `baslik` metadata stored in ChromaDB at ingestion |
| `Parça` | ChromaDB id (`chunk_N`), the same numbering as in `03_ingest.py` |
| `Mesafe` | Cosine distance from ChromaDB (smaller = closer) |

**Term check (extra, deterministic).** Vector search maps a concept that is *not* in the
document to the closest concept that is (e.g. "3 ders sınavı" → "tek ders sınavı"), and a small model then
invents a definition. So if the question contains a *number + word* pattern (e.g. `3 ders`), the same pattern
must appear in the retrieved texts (`3` = `üç`; `dört (4) yıllık` and `20 (yirmi) öğrenci` are accepted).
If it does not, the LLM is not called and the answer is *Bilmiyorum*. This is a plain Python check
(`terim_dogrula`), not a new technology.

If the model answers *Bilmiyorum*, no sources are printed.
If a step is missing, the scripts say which command to run first
(`python 01_convert.py`, `python 03_ingest.py`, or `brew services start ollama`).

**Proof that it works** – the answer is followed by the references, so you can see which
chunks it is grounded in:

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
| **PDF → 01** | Docling reads the real PDF | `file pdfs/sau_yonetmelik.pdf` says *PDF document, 17 pages*; `01_convert.py` prints "Dönüştürme tamam" |
| **01 → 02** | Chunker consumes Docling's Markdown | `ls -lh markdown/` shows the file; `02_chunk.py` reads exactly this path; output "53 → 96 → 88 chunks" |
| **02 → 03** | Same chunks are vectorised | Both print **88 chunks**; 03 prints **88 vectors, 4096 dims**, **88 records** |
| **03 → 04** | Query uses the stored vectors, no re-embedding of the document | `chroma_db/` folder exists; `04_query.py` only opens it (`PersistentClient` + `get_collection`); inspection one-liner shows count 88 |
| **04 end-to-end** | The answer comes from the regulation | Printed `Referans` / `Kaynaklar` list contains the article that holds the answer |
| **Same model on both sides** | Fair comparison of vectors | `grep EMBED_MODEL 03_ingest.py 04_query.py` → both `"qwen3-embedding"` |
| **No hallucination** | Out-of-scope question is refused | "Yemekhane saat kaçta açılır?" and "5 ders sınavı nedir?" → *Bilmiyorum: bu bilgi yönetmelikte bulunamadı.* |

**Suggested 5-minute live demo order**

1. Show Figure 1, then the table in section 2.
2. `ls pdfs markdown chroma_db` – three artifacts of the pipeline.
3. `head -30 markdown/sau_yonetmelik.md` – Docling's output.
4. `python 02_chunk.py` – chunk statistics and sample chunks.
5. `python 03_ingest.py` – 88 → 88 → 88.
6. `python 04_query.py "..."` with 2 in-scope questions and 1 out-of-scope question.

---

## 9. Test results

Tested on the 17-page *Uygulama Esasları* PDF (88 chunks), with Ollama, `llama3.2` and `qwen3-embedding` running locally.

| Question | Retrieval / reference | Answer | Verdict |
|---|---|---|---|
| Danışmanın görevleri nelerdir? | MADDE 6 ranked 1st (0.409) | Both (a) and (b) listed | ✅ |
| Onur öğrencisi olmak için not ortalaması kaç olmalı? | MADDE 24 ranked 1st (0.404) | "3.00-3.49" | ✅ correct but short (omits ≥3.50 high honour) |
| Tek ders sınavı nedir? | MADDE 34 ranked 1st (0.518) | Correct definition (once per study, GNO condition) | ✅ (after the generation options were added; before that the model repeated one sentence) |
| Sakarya Üniversitesi mezun olma şartları nelerdir? | MADDE 35 ranked 3rd by distance; `Referans` = MADDE 35 | Items (1)–(5) of MADDE 35, matching the PDF | ✅ |
| Yemekhane saat kaçta açılır? (not in the document) | – | "Bilmiyorum: bu bilgi yönetmelikte bulunamadı." | ✅ |
| Burs başvurusu nasıl yapılır? (not in the document) | – | "Bilmiyorum…" | ✅ |
| Bütünleme sınavı kaç gün sonra yapılır? (no duration in the document) | – | "Bilmiyorum…" | ✅ |
| 5 ders sınavı nedir? (concept not in the document) | – | "Bilmiyorum…", LLM not called (term check) | ✅ |
| Sakarya Üniversitesi rektörü kimdir? (name not in the document) | MADDE 44 ranked 1st | "Sakarya Üniversitesi Rektörü Sakarya Üniversitesi Rektörüdür." | ⚠️ circular, should have been *Bilmiyorum* |

Before the term check was added, "3 ders sınavı nedir?" was answered with an invented definition
("tek ders sınavının iki kez yapılması"), because the closest concept in the PDF is "tek ders sınavı" (MADDE 34).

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

- **The source list shows what was retrieved, not what the model used.** `Referans` is a
  heuristic (word overlap between the answer and the retrieved chunks). Distance alone is not a good
  indicator: for the graduation question the right article (MADDE 35) was only third by distance.
- **Small-model weaknesses are visible.** The answer to "Sakarya Üniversitesi rektörü kimdir?" is
  circular; answers can be shorter than the article (e.g. only "3.00-3.49" for honour students).
- **Article numbers come from a regex** on Docling's Markdown; because Docling sometimes
  mis-marks headings, a title and an article number can occasionally disagree.
- **No page numbers**: the Markdown conversion does not keep them; the article number is the reference.
- **"Bilmiyorum" depends on the model, plus one deterministic check.** There is no distance threshold
  (distances of valid and invalid questions overlap: 0.40–0.52 vs 0.55), and the term check only covers
  *number + word* patterns such as "3 ders"; a made-up concept without a number can still be matched to a
  similar real one.
- **The PDF is "Uygulama Esasları"** (implementation principles) of the regulation; the scripts and
  the prompt still call it "yönetmelik".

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
**high-dimensional vectors** (88 × 4096 numbers) and indexes them in a vector database (HNSW index)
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
- [x] Python environment managed with **conda** (`rag-project`, Python 3.11, reproducible via `environment.yml`)
- [x] No additional technology outside the specification
- [ ] Extras beyond the specification (kept small, inside `04_query.py`): reference + sources under the answer, and "Bilmiyorum" when the answer is not in the regulation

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
| What if the answer is not in the PDF? | The prompt forces "Bilmiyorum: bu bilgi yönetmelikte bulunamadı." |
| Why is the database persistent? | Ingestion is done once; queries reuse it. |
| What would you improve? | Bigger LLM, re-ranking, better table handling, answer with source article numbers. |

## 15. Troubleshooting

| Problem | Fix |
|---|---|
| `Failed to connect to Ollama` | `brew services start ollama`, then `curl http://localhost:11434` |
| `ModuleNotFoundError` | `conda activate rag-project` (prompt must show `(rag-project)`) |
| `Collection ... does not exist` in 04 | Run `python 03_ingest.py` first |
| First Docling run is slow | It downloads its models once; later runs are fast |
| `conda: command not found` | Close and re-open the terminal after `conda init zsh` |
| `CondaToSNonInteractiveError` | Run the two `conda tos accept ...` commands from Section 5 |
| Wrong interpreter in IntelliJ | Project Structure → SDK → Conda Environment → existing `rag-project` |

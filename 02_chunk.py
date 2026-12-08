from pathlib import Path
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

MD_PATH = Path("markdown/sau_yonetmelik.md")
if not MD_PATH.exists():
    raise SystemExit("HATA: Markdown yok. Önce çalıştırın: python 01_convert.py")
markdown_text = MD_PATH.read_text(encoding="utf-8")

# 1) Markdown başlıklarına göre böl (başlık metadata'ya da yazılır)
header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("##", "baslik")],
    strip_headers=False,
)
header_docs = header_splitter.split_text(markdown_text)

# 2) Uzun parçaları boyuta göre böl
size_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
)
all_chunks = size_splitter.split_documents(header_docs)

# 3) İçeriksiz (çok kısa) chunk'ları ele
MIN_LEN = 100
chunks = [c for c in all_chunks if len(c.page_content.strip()) >= MIN_LEN]

print(f"Başlık bazlı parça sayısı: {len(header_docs)}")
print(f"Ham chunk sayısı: {len(all_chunks)}")
print(f"Elenen kısa chunk: {len(all_chunks) - len(chunks)}")
print(f"Nihai chunk sayısı: {len(chunks)}")
lengths = [len(c.page_content) for c in chunks]
print(f"En kısa: {min(lengths)}, en uzun: {max(lengths)}, ortalama: {sum(lengths)//len(lengths)}")

print("\n--- Elenenler ---")
for c in all_chunks:
    if len(c.page_content.strip()) < MIN_LEN:
        print(repr(c.page_content[:80]))

for i in (0, 10, 20):
    if i < len(chunks):
        print(f"\n--- Chunk {i} ({len(chunks[i].page_content)} karakter) ---")
        print("metadata:", chunks[i].metadata)
        print(chunks[i].page_content)
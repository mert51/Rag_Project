from pathlib import Path
from docling.document_converter import DocumentConverter

PDF_PATH = Path("pdfs/sau_yonetmelik.pdf")
OUT_PATH = Path("markdown/sau_yonetmelik.md")

converter = DocumentConverter()
result = converter.convert(str(PDF_PATH))
markdown_text = result.document.export_to_markdown()

OUT_PATH.parent.mkdir(exist_ok=True)
OUT_PATH.write_text(markdown_text, encoding="utf-8")

print(f"Dönüştürme tamam: {OUT_PATH}")
print(f"Karakter sayısı: {len(markdown_text)}")
print("--- İlk 800 karakter ---")
print(markdown_text[:800])
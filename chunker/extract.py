# chunker/extract.py
import PyPDF2, re, json
from pathlib import Path
from google.cloud import storage

def clean_text(text: str) -> str:
    """Remove PDF artifacts: headers, footers, excessive whitespace."""
    # Remove page numbers like "  12  " on their own line
    text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
    # Collapse multiple newlines
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Remove hyphenation at line breaks
    text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)
    return text.strip()

def extract_pages(pdf_path: str) -> list[dict]:
    """Extract text per page with metadata."""
    pages = []
    with open(pdf_path, 'rb') as f:
        reader = PyPDF2.PdfReader(f)
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            text = clean_text(text)
            if len(text) > 100:  # skip near-empty pages
                pages.append({
                    "source": Path(pdf_path).name,
                    "page": page_num + 1,
                    "text": text,
                    "char_count": len(text),
                })
                print()
    return pages
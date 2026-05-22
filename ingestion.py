import io
import re
from collections import Counter
from typing import Dict, List

from pypdf import PdfReader


def _normalize_line(line: str) -> str:
    normalized = re.sub(r"\s+", " ", line.strip().lower())
    normalized = re.sub(r"\d+", "", normalized)
    return normalized.strip()


def _find_repeated_lines(pages: List[Dict]) -> set:
    counts = Counter()
    for page in pages:
        for line in page["text"].splitlines():
            norm = _normalize_line(line)
            if len(norm) > 3:
                counts[norm] += 1

    threshold = max(2, int(len(pages) * 0.5))
    repeated = {line for line, count in counts.items() if count >= threshold}
    return repeated


def _clean_page_text(text: str, repeated_lines: set) -> str:
    lines = []
    for line in text.splitlines():
        norm = _normalize_line(line)
        if norm and norm in repeated_lines:
            continue
        lines.append(line)

    joined = "\n".join(lines)
    joined = re.sub(r"-\n", "", joined)
    joined = re.sub(r"\n+", "\n", joined)
    joined = re.sub(r"\s+", " ", joined)
    return joined.strip()


def extract_pdf_pages(file_bytes: bytes, filename: str) -> List[Dict]:
    reader = PdfReader(io.BytesIO(file_bytes))
    pages: List[Dict] = []

    for index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append({"text": text, "metadata": {"source": filename, "page": index}})

    repeated = _find_repeated_lines(pages) if pages else set()
    cleaned_pages: List[Dict] = []

    for page in pages:
        cleaned = _clean_page_text(page["text"], repeated)
        cleaned_pages.append({"text": cleaned, "metadata": page["metadata"]})

    return cleaned_pages


def extract_markdown(file_bytes: bytes, filename: str) -> List[Dict]:
    text = file_bytes.decode("utf-8", errors="ignore")
    cleaned = re.sub(r"\s+", " ", text).strip()
    return [{"text": cleaned, "metadata": {"source": filename, "page": None}}]

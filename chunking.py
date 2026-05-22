import re
from typing import Dict, List

from unstructured.chunking.title import chunk_by_title
from unstructured.documents.elements import Text, Title


def _safe_section_title(element) -> str:
    meta = getattr(element, "metadata", None)
    if not meta:
        return "Untitled"
    for attr in ("section", "section_title", "title"):
        value = getattr(meta, attr, None)
        if value:
            return str(value)
    return "Untitled"


def build_chunks(docs: List[Dict]) -> List[Dict]:
    chunks: List[Dict] = []
    chunk_counter = 0

    for doc in docs:
        text = doc.get("text", "")
        metadata = doc["metadata"]
        elements: List[object] = []
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#") or re.match(r"^\d+(\.\d+)*\s+\S+", stripped):
                elements.append(Title(text=stripped.lstrip("#").strip()))
            else:
                elements.append(Text(text=stripped))
        chunked = chunk_by_title(
            elements,
            max_characters=1200,
            new_after_n_chars=1200,
            combine_text_under_n_chars=200,
        )

        for local_index, element in enumerate(chunked, start=1):
            chunk_text = (element.text or "").strip()
            if not chunk_text:
                continue
            chunk_counter += 1
            section_title = _safe_section_title(element)
            page_number = metadata.get("page")
            chunk_id = f"{metadata.get('source')}::p{page_number or 0}::c{local_index}"
            chunk_meta = {
                "source": metadata.get("source"),
                "page": page_number,
                "section": section_title,
                "chunk_id": chunk_id,
            }
            chunks.append({"id": f"chunk-{chunk_counter}", "text": chunk_text, "metadata": chunk_meta})

    return chunks

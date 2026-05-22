from typing import Dict, List, Tuple

from groq import Groq

from config import Settings
from observability import get_logger


logger = get_logger(__name__)


def _citation_label(chunk: Dict, index: int) -> str:
    meta = chunk.get("metadata", {})
    source = meta.get("source", "unknown")
    page = meta.get("page")
    section = meta.get("section", "")
    parts = [source]
    if page:
        parts.append(f"p{page}")
    if section:
        parts.append(section)
    label = " - ".join(parts)
    return f"C{index} ({label})"


def build_prompt(query: str, chunks: List[Dict]) -> Tuple[str, List[str]]:
    citations = []
    context_blocks = []

    for idx, chunk in enumerate(chunks, start=1):
        label = _citation_label(chunk, idx)
        citations.append(label)
        context_blocks.append(f"[{label}] {chunk['text']}")

    context_text = "\n\n".join(context_blocks) if context_blocks else ""
    prompt = (
        "You are a technical documentation assistant. Use ONLY the context to answer. "
        "If the answer is not in the context, say 'Information not found in the provided documents.' "
        "Cite sources inline using the citation labels in brackets, for example [C1 (source - p1)].\n\n"
        f"Question: {query}\n\n"
        f"Context:\n{context_text}\n\n"
        "Answer:"
    )
    return prompt, citations


def generate_answer(query: str, chunks: List[Dict], settings: Settings) -> Tuple[str, str, List[str]]:
    prompt, citations = build_prompt(query, chunks)
    if not settings.groq_api_key:
        logger.error("GROQ_API_KEY not set; cannot generate")
        return "GROQ_API_KEY is not set. Add it to your environment.", prompt, citations

    client = Groq(api_key=settings.groq_api_key)
    response = client.chat.completions.create(
        model=settings.groq_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    answer = (response.choices[0].message.content or "").strip()
    if "Information not found" not in answer and not any(c.split(" ")[0] in answer for c in citations):
        answer = f"{answer}\n\nInformation not found in the provided documents."
    return answer, prompt, citations

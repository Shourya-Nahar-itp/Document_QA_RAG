from typing import Dict, List

import cohere

from config import Settings
from observability import get_logger


logger = get_logger(__name__)


def rerank_chunks(query: str, chunks: List[Dict], settings: Settings) -> List[Dict]:
    if not chunks:
        return []
    if not settings.cohere_api_key:
        logger.warning("COHERE_API_KEY not set; skipping rerank")
        return chunks[: settings.top_k_rerank]

    client = cohere.Client(settings.cohere_api_key)
    documents = [c["text"] for c in chunks]
    response = client.rerank(
        model=settings.cohere_rerank_model,
        query=query,
        documents=documents,
        top_n=settings.top_k_rerank,
    )
    reranked: List[Dict] = []
    for item in response.results:
        chunk = chunks[item.index]
        chunk["rerank_score"] = item.relevance_score
        reranked.append(chunk)
    return reranked

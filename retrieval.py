import re
from typing import Dict, List

import chromadb
from rank_bm25 import BM25Okapi

from config import Settings
from observability import get_logger


logger = get_logger(__name__)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def _rrf_score(rank: int, k: int = 60) -> float:
    return 1.0 / (k + rank)


class HybridRetriever:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        from sentence_transformers import SentenceTransformer

        self.embedder = SentenceTransformer(settings.embedding_model)
        self.client = chromadb.PersistentClient(path=settings.chroma_dir)
        self.collection = self.client.get_or_create_collection(settings.collection_name)
        self.ids: List[str] = []
        self.corpus: List[str] = []
        self.metadatas: List[Dict] = []
        self.bm25: BM25Okapi | None = None
        self._load_existing()

    def _build_bm25(self) -> None:
        if not self.corpus:
            self.bm25 = None
            return
        tokenized = [_tokenize(doc) for doc in self.corpus]
        self.bm25 = BM25Okapi(tokenized)

    def _load_existing(self) -> None:
        data = self.collection.get(include=["documents", "metadatas"])
        ids = list(data.get("ids", []))
        if not ids:
            return
        self.ids = ids
        self.corpus = list(data.get("documents", []))
        self.metadatas = list(data.get("metadatas", []))
        self._build_bm25()
        logger.info("Loaded %s chunks from Chroma", len(self.ids))

    def add_chunks(self, chunks: List[Dict]) -> None:
        if not chunks:
            return
        texts = [c["text"] for c in chunks]
        ids = [c["id"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        embeddings = self.embedder.encode(texts, normalize_embeddings=True).tolist()
        self.collection.add(documents=texts, embeddings=embeddings, metadatas=metadatas, ids=ids)
        self.ids.extend(ids)
        self.corpus.extend(texts)
        self.metadatas.extend(metadatas)
        self._build_bm25()
        logger.info("Added %s chunks", len(ids))

    def dense_search(self, query: str, top_k: int) -> List[Dict]:
        if not self.ids:
            return []
        query_emb = self.embedder.encode([query], normalize_embeddings=True).tolist()
        res = self.collection.query(
            query_embeddings=query_emb,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        results: List[Dict] = []
        for i, doc_id in enumerate(res["ids"][0]):
            results.append(
                {
                    "id": doc_id,
                    "text": res["documents"][0][i],
                    "metadata": res["metadatas"][0][i],
                    "rank": i + 1,
                    "source": "dense",
                }
            )
        return results

    def sparse_search(self, query: str, top_k: int) -> List[Dict]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(_tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        results: List[Dict] = []
        for rank, idx in enumerate(ranked, start=1):
            results.append(
                {
                    "id": self.ids[idx],
                    "text": self.corpus[idx],
                    "metadata": self.metadatas[idx],
                    "rank": rank,
                    "source": "sparse",
                }
            )
        return results

    def hybrid_search(self, query: str, top_k_dense: int, top_k_sparse: int, fused_k: int) -> List[Dict]:
        dense = self.dense_search(query, top_k_dense)
        sparse = self.sparse_search(query, top_k_sparse)

        fused: Dict[str, Dict] = {}
        for item in dense:
            fused[item["id"]] = {
                "text": item["text"],
                "metadata": item["metadata"],
                "score": _rrf_score(item["rank"]),
            }
        for item in sparse:
            existing = fused.get(item["id"])
            score = _rrf_score(item["rank"])
            if existing:
                existing["score"] += score
            else:
                fused[item["id"]] = {
                    "text": item["text"],
                    "metadata": item["metadata"],
                    "score": score,
                }

        ranked = sorted(fused.values(), key=lambda x: x["score"], reverse=True)
        return ranked[:fused_k]

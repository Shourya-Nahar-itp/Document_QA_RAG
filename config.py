from dataclasses import dataclass
import os


@dataclass
class Settings:
    chroma_dir: str = os.getenv("CHROMA_DIR", "./data/chroma")
    collection_name: str = os.getenv("COLLECTION_NAME", "doc_qa")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    cohere_api_key: str = os.getenv("COHERE_API_KEY", "")
    cohere_rerank_model: str = os.getenv("COHERE_RERANK_MODEL", "rerank-english-v3.0")
    top_k_dense: int = int(os.getenv("TOP_K_DENSE", "15"))
    top_k_sparse: int = int(os.getenv("TOP_K_SPARSE", "15"))
    fused_k: int = int(os.getenv("FUSED_K", "25"))
    top_k_rerank: int = int(os.getenv("TOP_K_RERANK", "5"))


def load_settings() -> Settings:
    return Settings()

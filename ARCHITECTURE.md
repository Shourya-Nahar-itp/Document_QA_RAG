# RAG Architecture Overview

This project implements a production-style Retrieval-Augmented Generation (RAG) pipeline for technical documentation. The system is modular and split into ingestion, chunking, retrieval, reranking, and generation.

## End-to-End Flow

1. Upload documents in the Streamlit UI.
2. Extract text from PDFs or Markdown files.
3. Clean text by removing repeated headers/footers and fixing broken formatting.
4. Split text into section-aware chunks with metadata.
5. Embed chunks and persist them in ChromaDB.
6. Retrieve candidate chunks with hybrid dense + BM25 search.
7. Fuse candidates with Reciprocal Rank Fusion (RRF).
8. Rerank candidates with Cohere Rerank API.
9. Send reranked chunks to Groq (Llama 3) with a grounded prompt.
10. Return an answer with inline citations.

## Prompt Structure (Sent to the LLM)

The app builds a prompt that includes the user query plus the top reranked chunks:

- System instruction: Answer only from the provided context.
- Question: The user query.
- Context: A list of chunks, each labeled with a citation identifier.

Example (simplified):

"""
You are a technical documentation assistant. Use ONLY the context to answer...

Question: <user query>

Context:
[C1 (source - p1)] chunk text...
[C2 (source - p3)] chunk text...

Answer:
"""

## Key Modules

- app.py: Streamlit UI, chat loop, and orchestration.
- ingestion.py: PDF/Markdown text extraction and cleaning.
- chunking.py: Section-aware splitting and chunk creation.
- retrieval.py: Chroma dense search + BM25 sparse search + fusion.
- rerank.py: Cohere rerank integration.
- generation.py: Prompt assembly and LLM generation.
- config.py: Centralized settings from environment.
- observability.py: Logging setup.

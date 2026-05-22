# Doc QA RAG

Doc QA RAG is a Streamlit app for question answering over uploaded technical documents.
It supports PDF and Markdown uploads, splits content into chunks, indexes them in ChromaDB,
retrieves relevant passages with hybrid search, optionally reranks them with Cohere, and
generates grounded answers with Groq.

## What This Project Does

- Upload technical documents through a web UI
- Extract and clean text from PDFs and Markdown
- Break documents into section-aware chunks
- Store chunks in a persistent vector database
- Retrieve relevant chunks using:
  - dense semantic search
  - BM25 sparse keyword search
  - Reciprocal Rank Fusion
- Optionally rerank results with Cohere
- Send the best chunks to an LLM for answer generation
- Show citations and source chunks alongside the answer

## High-Level Flow

1. User uploads documents in the Streamlit app.
2. `ingestion.py` extracts text from each file.
3. `chunking.py` converts the text into smaller chunks with metadata.
4. `retrieval.py` embeds and stores chunks in ChromaDB.
5. On a question, the app retrieves candidates with dense + BM25 search.
6. `rerank.py` refines the candidate list if Cohere is configured.
7. `generation.py` builds a grounded prompt and calls Groq.
8. The app displays the answer, citations, and retrieved context.

## Project Structure

- `app.py` - Streamlit UI and orchestration
- `config.py` - Environment-based settings
- `ingestion.py` - PDF and Markdown extraction
- `chunking.py` - Chunk creation and metadata
- `retrieval.py` - Hybrid retrieval with ChromaDB and BM25
- `rerank.py` - Cohere reranking
- `generation.py` - Prompt construction and LLM answer generation
- `observability.py` - Logging setup
- `ARCHITECTURE.md` - Detailed architecture notes
- `RUN_STREAMLIT.md` - Local run instructions for Windows

## Requirements

- Python 3.11+
- A Groq API key for answer generation
- A Cohere API key for reranking

The app can still run without API keys, but:

- without `GROQ_API_KEY`, answer generation is disabled
- without `COHERE_API_KEY`, reranking is skipped

## Setup

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install uv
uv pip install -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file in the project root and add:

```env
GROQ_API_KEY=your_groq_key
COHERE_API_KEY=your_cohere_key
```

Optional configuration:

```env
CHROMA_DIR=./data/chroma
COLLECTION_NAME=doc_qa
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
GROQ_MODEL=llama-3.1-8b-instant
COHERE_RERANK_MODEL=rerank-english-v3.0
TOP_K_DENSE=15
TOP_K_SPARSE=15
FUSED_K=25
TOP_K_RERANK=5
LOG_LEVEL=INFO
```

### 4. Run the app

```powershell
streamlit run app.py
```

## How The Retrieval Works

This project uses a hybrid retrieval strategy:

- Dense search:
  - uses sentence embeddings
  - finds semantically similar chunks
- Sparse search:
  - uses BM25
  - finds chunks with strong keyword overlap
- Fusion:
  - combines both rankings with Reciprocal Rank Fusion
- Reranking:
  - uses Cohere to reorder the fused results by relevance

This setup is useful for technical documentation because exact terms, product names,
error codes, and API names often matter as much as semantic similarity.

## Data Storage

ChromaDB persists its local index in:

```text
./data/chroma
```

That means uploaded chunks remain available across app restarts.

## Notes On Citations

Each chunk stores metadata such as:

- source file name
- page number
- section title
- chunk id

Those values are used to build citation labels in the generated prompt and to display
the retrieved sources in the UI.

## Troubleshooting

- If the app starts but cannot answer questions, check that `GROQ_API_KEY` is set.
- If reranking is skipped, check that `COHERE_API_KEY` is set.
- If ChromaDB looks empty, upload documents again or verify the `CHROMA_DIR` path.
- If PDFs extract poorly, the issue is usually in the source PDF text layer, not the app.

## Further Reading

- `ARCHITECTURE.md` for a deeper explanation of the pipeline



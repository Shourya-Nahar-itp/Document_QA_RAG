import os

import streamlit as st
from dotenv import dotenv_values, load_dotenv

from chunking import build_chunks
from config import load_settings
from generation import generate_answer
from ingestion import extract_markdown, extract_pdf_pages
from observability import get_logger
from rerank import rerank_chunks
from retrieval import HybridRetriever


dotenv_path = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(dotenv_path, override=True)
settings = load_settings()
logger = get_logger(__name__)

env_exists = os.path.exists(dotenv_path)
env_size = os.path.getsize(dotenv_path) if env_exists else 0
env_values = dotenv_values(dotenv_path) if env_exists else {}
has_groq = bool(env_values.get("GROQ_API_KEY"))
logger.info(".env path=%s exists=%s size=%s", dotenv_path, env_exists, env_size)
logger.info(".env has GROQ_API_KEY=%s", has_groq)

if not settings.groq_api_key and env_values.get("GROQ_API_KEY"):
    settings.groq_api_key = env_values["GROQ_API_KEY"]

if settings.groq_api_key:
    logger.info("GROQ_API_KEY loaded (length=%s)", len(settings.groq_api_key))
else:
    logger.warning("GROQ_API_KEY is missing or not loaded")

st.set_page_config(page_title="Doc QA RAG", page_icon="📘", layout="wide")

if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "ingested_files" not in st.session_state:
    st.session_state.ingested_files = set()
if "doc_metadata" not in st.session_state:
    st.session_state.doc_metadata = []


def get_retriever() -> HybridRetriever:
    if st.session_state.retriever is None:
        with st.spinner("Initializing retrieval engine (first run may download models)..."):
            st.session_state.retriever = HybridRetriever(settings)
    return st.session_state.retriever

st.title("Technical Documentation RAG")

with st.sidebar:
    st.header("Upload Documents")
    uploads = st.file_uploader(
        "Upload PDFs or Markdown",
        type=["pdf", "md", "markdown"],
        accept_multiple_files=True,
    )
    ingest_clicked = st.button("Process Uploads")
    st.divider()
    st.subheader("Upload Status")
    indexed_chunks = (
        len(st.session_state.retriever.ids)
        if st.session_state.retriever is not None
        else 0
    )
    st.write(f"Indexed chunks: {indexed_chunks}")
    if st.session_state.doc_metadata:
        st.subheader("Document Metadata")
        st.json(st.session_state.doc_metadata)

if ingest_clicked and uploads:
    with st.spinner("Processing documents..."):
        retriever = get_retriever()
        for file in uploads:
            if file.name in st.session_state.ingested_files:
                continue
            data = file.read()
            if file.name.lower().endswith(".pdf"):
                docs = extract_pdf_pages(data, file.name)
            else:
                docs = extract_markdown(data, file.name)
            chunks = build_chunks(docs)
            retriever.add_chunks(chunks)
            st.session_state.ingested_files.add(file.name)
            st.session_state.doc_metadata.append(
                {"source": file.name, "pages": len(docs), "chunks": len(chunks)}
            )
        st.success("Documents indexed.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

query = st.chat_input("Ask a question about the uploaded docs")
if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.spinner("Retrieving context..."):
        retriever = get_retriever()
        candidates = retriever.hybrid_search(
            query,
            settings.top_k_dense,
            settings.top_k_sparse,
            settings.fused_k,
        )
        reranked = rerank_chunks(query, candidates, settings)

    with st.spinner("Generating answer..."):
        answer, prompt, citations = generate_answer(query, reranked, settings)

    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.markdown(answer)

    if reranked:
        st.subheader("Sources and Retrieved Chunks")
        for idx, chunk in enumerate(reranked, start=1):
            meta = chunk.get("metadata", {})
            label = citations[idx - 1] if idx - 1 < len(citations) else f"C{idx}"
            title = f"{label} | {meta.get('source')} | page {meta.get('page')}"
            with st.expander(title):
                st.write(chunk["text"])
                st.json(meta)

    with st.expander("Prompt sent to LLM"):
        st.code(prompt)

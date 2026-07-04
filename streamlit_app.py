import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from data_loader import COLLECTION, EMBED_MODEL
from llm import OLLAMA_MODEL
from rag_service import clear_db, ingest_pdf, query_pdf

load_dotenv()

st.set_page_config(page_title="RAG AI App", page_icon="📄", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("RAG AI App")
st.caption("Upload PDFs, then ask questions about your documents.")

with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
    top_k = st.slider("Context chunks", min_value=1, max_value=10, value=5)

    if st.button("Ingest PDF", type="primary", disabled=uploaded is None):
        with st.spinner("Chunking and embedding..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = tmp.name
            try:
                count = ingest_pdf(tmp_path, source_id=uploaded.name)
                st.success(f"Ingested {count} chunks from **{uploaded.name}**")
            finally:
                Path(tmp_path).unlink(missing_ok=True)

    st.divider()
    st.markdown("**Settings**")
    st.text(f"Embeddings: {EMBED_MODEL}")
    st.text(f"LLM: {OLLAMA_MODEL}")
    st.text(f"Collection: {COLLECTION}")

    if st.button("Clear chat"):
        st.session_state.messages = []
        try:
            clear_db()
            st.success("Chat and vector database cleared.")
        except Exception as exc:
            st.error(f"Could not clear database: {exc}")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.markdown(f"- `{source}`")

if prompt := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching and generating answer..."):
            try:
                result = query_pdf(prompt, top_k=top_k)
                st.markdown(result.answer)
                if result.sources:
                    with st.expander("Sources"):
                        for source in result.sources:
                            st.markdown(f"- `{source}`")
            except Exception as exc:
                result = None
                st.error(f"Error: {exc}")

    if result is not None:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result.answer,
                "sources": result.sources,
            }
        )

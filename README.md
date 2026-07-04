# RAG AI App

A local-first Retrieval-Augmented Generation (RAG) app for PDF documents. Upload PDFs, embed them into a vector database, and chat with your documents using a local LLM — no cloud API keys required for embeddings or generation.

<p align="center">
  <img src="docs/screenshot.png" alt="RAG AI App — Streamlit chat UI with PDF upload sidebar" width="800" />
  <br />
</p>

## Features

- **PDF ingestion** — Upload PDFs, chunk text, and store embeddings in [Qdrant](https://qdrant.tech/)
- **Semantic search** — Retrieve the most relevant passages for each question
- **Grounded answers** — Answers are generated from retrieved context only
- **Source citations** — See which document(s) each answer came from
- **Fully local stack** — FastEmbed (`BAAI/bge-base-en-v1.5`) + [Ollama](https://ollama.com/) (default: `mistral`)
- **Two interfaces**
  - **Streamlit UI** — Interactive chat and document management
  - **FastAPI + Inngest** — Event-driven ingest/query for automation or integrations

## How it works

```
PDF → chunk → embed (FastEmbed) → Qdrant
                                      ↓
User question → embed query → top-k search → context + Ollama → answer
```

1. A PDF is split into overlapping sentence chunks.
2. Chunks are embedded with a local BGE model and stored in Qdrant.
3. On each question, the query is embedded, similar chunks are retrieved, and Ollama generates an answer from that context.

## Prerequisites

| Service                                                 | Purpose                | Default URL              |
| ------------------------------------------------------- | ---------------------- | ------------------------ |
| [Qdrant](https://qdrant.tech/documentation/quickstart/) | Vector database        | `http://localhost:6333`  |
| [Ollama](https://ollama.com/)                           | Local LLM              | `http://localhost:11434` |
| [uv](https://docs.astral.sh/uv/)                        | Python package manager | —                        |

**Python:** 3.13+

### Quick start for dependencies

**Qdrant (Docker):**

```bash
docker run -p 6333:6333 qdrant/qdrant
```

**Ollama:**

```bash
ollama pull mistral
ollama serve
```

## Installation

```bash
git clone https://github.com/<your-username>/RAG-AI-app.git
cd RAG-AI-app
uv sync
```

Optional environment variables (create a `.env` file in the project root):

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=mistral
```

## Usage

### Streamlit UI (recommended)

```bash
uv run streamlit run streamlit_app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`).

1. Upload a PDF in the sidebar
2. Click **Ingest PDF**
3. Ask questions in the chat
4. Expand **Sources** on any answer to see cited documents

Use the sidebar slider to adjust how many context chunks (`top_k`, 1–10) are sent to the LLM.

### FastAPI + Inngest (API / background jobs)

```bash
uv run uvicorn main:app --reload
```

Exposes Inngest functions for:

| Event              | Description                                           |
| ------------------ | ----------------------------------------------------- |
| `rag/ingest_pdf`   | Ingest a PDF from `pdf_path` (optional `source_id`)   |
| `rag/query_pdf_ai` | Query with `question` (optional `top_k`, default `5`) |

## Tech stack

- **[Streamlit](https://streamlit.io/)** — Web UI
- **[FastAPI](https://fastapi.tiangolo.com/)** + **[Inngest](https://www.inngest.com/)** — Async event handlers
- **[LlamaIndex](https://www.llamaindex.ai/)** — PDF reading and text splitting
- **[FastEmbed](https://github.com/qdrant/fastembed)** — Local embeddings (`BAAI/bge-base-en-v1.5`)
- **[Qdrant](https://qdrant.tech/)** — Vector search
- **[Ollama](https://ollama.com/)** — Local LLM inference

## Configuration reference

| Setting              | Location           | Default                 |
| -------------------- | ------------------ | ----------------------- |
| Embedding model      | `data_loader.py`   | `BAAI/bge-base-en-v1.5` |
| Chunk size / overlap | `data_loader.py`   | `1000` / `200`          |
| Qdrant URL           | `vector_db.py`     | `http://localhost:6333` |
| Collection name      | `data_loader.py`   | `rag_docs_bge_base`     |
| Ollama model         | `.env` or `llm.py` | `mistral`               |

## License

See [LICENSE](LICENSE).

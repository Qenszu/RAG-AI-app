import uuid

from custom_types import RAGQueryResult
from data_loader import COLLECTION, EMBED_DIM, embed_query, embed_text, load_and_chunk_pdf
from llm import generate_answer
from vector_db import QdrantStorage


def ingest_pdf(pdf_path: str, source_id: str | None = None) -> int:
    source_id = source_id or pdf_path
    chunks = load_and_chunk_pdf(pdf_path)
    if not chunks:
        return 0

    vectors = embed_text(chunks)
    ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
    payloads = [{"source": source_id, "text": chunks[i]} for i in range(len(chunks))]
    QdrantStorage(collection=COLLECTION, dim=EMBED_DIM).upsert(ids, vectors, payloads)
    return len(chunks)


def query_pdf(question: str, top_k: int = 5) -> RAGQueryResult:
    query_vec = embed_query(question)
    found = QdrantStorage(collection=COLLECTION, dim=EMBED_DIM).search(query_vec, top_k)

    if not found["contexts"]:
        return RAGQueryResult(
            answer="No documents found. Upload and ingest a PDF first.",
            sources=[],
            num_contexts=0,
        )

    context_blocks = "\n\n".join(f"- {c}" for c in found["contexts"])
    user_content = (
        "Use the following context to answer the question.\n\n"
        f"Context:\n{context_blocks}\n\n"
        f"Question: {question}\n\n"
        "Answer concisely using only the context above."
    )
    answer = generate_answer(
        "You answer questions using only the context provided. If the context is insufficient, say you do not know.",
        user_content,
    )
    return RAGQueryResult(
        answer=answer,
        sources=found["sources"],
        num_contexts=len(found["contexts"]),
    )


def clear_db() -> None:
    QdrantStorage(collection=COLLECTION, dim=EMBED_DIM).clear(dim=EMBED_DIM)

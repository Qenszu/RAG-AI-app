from fastembed import TextEmbedding
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter

# Free local model — runs on your machine, no API key or tokens required.
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
EMBED_DIM = 768
COLLECTION = "rag_docs_bge_base"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)
_embedder: TextEmbedding | None = None


def _get_embedder() -> TextEmbedding:
    global _embedder
    if _embedder is None:
        _embedder = TextEmbedding(model_name=EMBED_MODEL)
    return _embedder


def load_and_chunk_pdf(path: str):
    docs = PDFReader().load_data(file=path)
    texts = [d.text for d in docs if getattr(d, "text", None)]
    chunks = []
    for t in texts:
        chunks.extend(splitter.split_text(t))
    return chunks


def embed_text(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    return [v.tolist() for v in _get_embedder().embed(texts)]


def embed_query(query: str) -> list[float]:
    return embed_text([QUERY_PREFIX + query])[0]


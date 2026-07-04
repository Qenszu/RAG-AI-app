import logging

import inngest
import inngest.fast_api
from dotenv import load_dotenv
from fastapi import FastAPI

from custom_types import RAGQueryResult, RAGUpsertResult
from rag_service import ingest_pdf, query_pdf

load_dotenv()

inngest_client = inngest.Inngest(
    app_id="rag-ai-app",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer(),
)


@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf"),
)
async def rag_ingest_pdf(ctx: inngest.Context):
    pdf_path = ctx.event.data["pdf_path"]
    source_id = ctx.event.data.get("source_id", pdf_path)

    def _ingest() -> RAGUpsertResult:
        return RAGUpsertResult(ingested=ingest_pdf(pdf_path, source_id))

    ingested = await ctx.step.run("ingest-pdf", _ingest, output_type=RAGUpsertResult)
    return ingested.model_dump()


@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai"),
)
async def rag_query_pdf_ai(ctx: inngest.Context):
    question = ctx.event.data["question"]
    top_k = int(ctx.event.data.get("top_k", 5))

    def _query() -> RAGQueryResult:
        return query_pdf(question, top_k)

    result = await ctx.step.run("query-pdf", _query, output_type=RAGQueryResult)
    return result.model_dump()


app = FastAPI()

inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf_ai])

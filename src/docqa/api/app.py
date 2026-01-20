"""HTTP API and the bundled single-page UI."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from docqa import __version__
from docqa.api.schemas import AnswerOut, AskIn, DocumentOut, UploadOut
from docqa.config import Settings, get_settings
from docqa.embeddings import EmbeddingError
from docqa.ingestion.loaders import UnreadableDocument, UnsupportedFileType
from docqa.llm.base import LLMError
from docqa.service import DocQAService

STATIC = Path(__file__).parent / "static"
log = logging.getLogger(__name__)


def get_service(request: Request) -> DocQAService:
    svc: DocQAService = request.app.state.service
    return svc


# Module level, so FastAPI can resolve the annotation under `from __future__ import annotations`.
Service = Annotated[DocQAService, Depends(get_service)]


def create_app(settings: Settings | None = None, service: DocQAService | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = svc = service or DocQAService(settings)
        if settings.seed_dir is not None:
            svc.seed(settings.seed_dir)
        yield

    app = FastAPI(
        title="Grounded Doc Q&A",
        version=__version__,
        description="Upload documents, ask questions, get answers that cite file and page.",
        lifespan=lifespan,
    )

    @app.get("/api/health")
    def health(svc: Service) -> dict[str, object]:
        return {
            "status": "ok",
            "version": __version__,
            "documents": len(svc.list_documents()),
            "chunks": len(svc.retriever),
            "embedder": svc.embedder.name,
        }

    @app.get("/api/documents")
    def list_documents(svc: Service) -> list[DocumentOut]:
        return [DocumentOut.of(d) for d in svc.list_documents()]

    @app.post("/api/documents", status_code=status.HTTP_201_CREATED)
    async def upload(svc: Service, file: Annotated[UploadFile, File()]) -> UploadOut:
        limit = settings.max_upload_mb * 1024 * 1024
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, f"file is larger than {settings.max_upload_mb} MB")
        filename = Path(file.filename or "upload").name  # never trust client paths
        try:
            # Parsing and embedding are blocking; keep them off the event loop.
            result = await run_in_threadpool(svc.ingest, filename, data)
        except UnsupportedFileType as exc:
            raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(exc)) from exc
        except UnreadableDocument as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        except EmbeddingError as exc:
            log.exception("embedding failed during upload")
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "the embedding service is unavailable, try again later"
            ) from exc
        return UploadOut(document=DocumentOut.of(result.document), duplicate=result.duplicate)

    @app.delete("/api/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_document(svc: Service, document_id: str) -> None:
        if not svc.delete_document(document_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "document not found")

    @app.post("/api/ask")
    def ask(svc: Service, body: AskIn) -> AnswerOut:
        try:
            answer = svc.ask(
                body.question.strip(),
                top_k=body.top_k,
                document_ids=set(body.document_ids) if body.document_ids else None,
            )
        except LLMError as exc:
            log.exception("generation failed")
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"the language model failed: {exc}") from exc
        log.info(
            "ask answered=%s citations=%d latency=%s usage=%s",
            answer.answerable,
            len(answer.citations),
            answer.latency_ms,
            answer.usage,
        )
        return AnswerOut.of(answer)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app

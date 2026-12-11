"""HTTP ходов диалога, загрузка PDF и слушатель очереди текста.

Сайт ходит в /v1/turns, /v1/threads и /v1/documents. Очередь orchestra.index
по-прежнему принимает уже извлечённый текст, но API сайта туда ничего не публикует:
pdf приходит сюда напрямую.
"""

import json
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from faststream.rabbit import Channel, ExchangeType, QueueType, RabbitBroker, RabbitExchange, RabbitQueue
from faststream.middlewares import AckPolicy

from demo_orchestra.config import Settings
from demo_orchestra.constants import (
    DEAD_LETTER_STRATEGY,
    DELIVERY_LIMIT,
    INDEX_DLQ,
    INDEX_DLX,
    INDEX_QUEUE,
    SERVICE_TOKEN_HEADER,
    USER_ID_HEADER,
)
from demo_orchestra.documents import PdfTextError, chunk_text, pdf_text
from demo_orchestra.embeddings import EmbedError, RemoteE5Embeddings
from demo_orchestra.graph import ModelsFor, RunningTurns, build_graph, read_thread, stream_turn
from demo_orchestra.log_manager import logger
from demo_orchestra.schemas import (
    DocumentItem,
    DocumentListResponse,
    DocumentResponse,
    IndexMessage,
    ModelItem,
    ModelListResponse,
    ThreadView,
    TurnRequest,
)
from demo_orchestra.vectors import (
    ChunkStore,
    MemoryChunkStore,
    MemoryThreads,
    PostgresChunkStore,
    PostgresThreads,
    ThreadDirectory,
)

PDF_LIMIT = 15 * 1024 * 1024


def create_app(
    settings: Settings,
    *,
    models_for: ModelsFor | None = None,
    store: ChunkStore | None = None,
    threads: ThreadDirectory | None = None,
    checkpointer: MemorySaver | None = None,
    connect_broker: bool = True,
) -> FastAPI:
    broker = RabbitBroker(
        settings.RABBITMQ_URL,
        default_channel=Channel(prefetch_count=1),
        logger=logging.getLogger("demo_orchestra"),
    )
    injected = store is not None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if not injected:
            if not settings.DATABASE_URL:
                raise RuntimeError("Задайте DATABASE_URL")
            async with AsyncPostgresSaver.from_conn_string(settings.DATABASE_URL) as saver:
                await saver.setup()
                embeddings = RemoteE5Embeddings(
                    settings.EMBED_URL,
                    settings.embed_api_key(),
                    settings.EMBED_MODEL,
                )
                pg_store = PostgresChunkStore(settings.DATABASE_URL, embeddings)
                pg_threads = PostgresThreads(settings.DATABASE_URL)
                pg_store.setup()
                pg_threads.setup()
                app.state.store = pg_store
                app.state.threads = pg_threads
                app.state.graph = build_graph(models_for or _models_for(settings), pg_store, saver)
                async with _broker_session(broker, app, connect_broker):
                    yield
            return
        async with _broker_session(broker, app, connect_broker):
            yield

    app = FastAPI(title="orchestra", lifespan=lifespan)
    app.state.settings = settings
    app.state.store = store if store is not None else MemoryChunkStore(
        RemoteE5Embeddings(settings.EMBED_URL, settings.embed_api_key(), settings.EMBED_MODEL)
    )
    app.state.threads = threads if threads is not None else MemoryThreads()
    app.state.graph = None
    app.state.turns = RunningTurns()
    app.state.rabbit_ok = False
    app.state.broker = broker
    if injected:
        app.state.graph = build_graph(
            models_for or _models_for(settings),
            app.state.store,
            checkpointer or MemorySaver(),
        )
    _subscribe(broker, app)

    def user_id(
        service_token: str = Header(alias=SERVICE_TOKEN_HEADER),
        current_user: str = Header(alias=USER_ID_HEADER),
    ) -> str:
        """Служебный токен и id пользователя. Браузер эти заголовки не шлёт, их ставит API."""
        expected = settings.SERVICE_TOKEN.get_secret_value()
        if service_token != expected:
            raise HTTPException(status_code=401, detail="неверный служебный токен")
        user = current_user.strip()
        if not user:
            raise HTTPException(status_code=400, detail="пустой пользователь")
        return user

    @app.get("/health")
    async def health() -> dict[str, str]:
        """503, пока нет соединения с RabbitMQ. Сам ход диалога брокер не использует."""
        if not app.state.rabbit_ok:
            raise HTTPException(status_code=503, detail="брокер недоступен")
        return {"status": "ok"}

    @app.get("/v1/models", response_model=ModelListResponse)
    async def models(_current: str = Depends(user_id)) -> ModelListResponse:
        """Список моделей из настроек. Прокси не опрашивается."""
        return ModelListResponse(
            default=settings.LLM_MODEL,
            models=[ModelItem(id=item.id, label=item.label) for item in settings.models()],
        )

    @app.post("/v1/turns")
    async def turn(body: TurnRequest, current: str = Depends(user_id)) -> StreamingResponse:
        graph = app.state.graph
        if graph is None:
            raise HTTPException(status_code=503, detail="оркестратор ещё стартует")
        try:
            model = settings.resolve_model(body.model)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="неизвестная модель") from exc

        async def frames() -> AsyncIterator[str]:
            async for event in stream_turn(
                graph,
                app.state.threads,
                app.state.turns,
                current,
                body.thread_id,
                body.text.strip(),
                model,
            ):
                yield _frame(event)

        return StreamingResponse(frames(), media_type="text/event-stream")

    @app.post("/v1/turns/{turn_id}/cancel", status_code=204)
    async def cancel_turn(turn_id: str, current: str = Depends(user_id)) -> Response:
        """Останавливает ещё идущий ход этого пользователя. Чужой и уже снятый — 404."""
        if not app.state.turns.cancel(current, turn_id):
            raise HTTPException(status_code=404, detail="ход не найден")
        return Response(status_code=204)

    @app.get("/v1/threads/{thread_id}", response_model=ThreadView)
    async def thread(thread_id: str, current: str = Depends(user_id)) -> ThreadView:
        graph = app.state.graph
        if graph is None:
            raise HTTPException(status_code=503, detail="оркестратор ещё стартует")
        try:
            messages = await read_thread(graph, app.state.threads, current, thread_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="диалог не найден") from None
        return ThreadView.model_validate({"id": thread_id, "messages": messages})

    @app.post("/v1/documents", response_model=DocumentResponse)
    async def upload(file: UploadFile, current: str = Depends(user_id)) -> DocumentResponse:
        """Кладёт pdf на диск, режет текст и считает векторы через FastEmbed на ноде."""
        filename = Path(file.filename or "document.pdf").name
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=415, detail="нужен pdf")
        data = await file.read(PDF_LIMIT + 1)
        if len(data) > PDF_LIMIT:
            raise HTTPException(status_code=413, detail="pdf больше 15 МБ")
        if not data.startswith(b"%PDF"):
            raise HTTPException(status_code=415, detail="файл не похож на pdf")
        try:
            text = pdf_text(data)
        except PdfTextError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        document_id = _new_id()
        path = _pdf_path(settings, current, document_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        try:
            saved = app.state.store.add(current, document_id, filename, chunk_text(text))
        except EmbedError as exc:
            path.unlink(missing_ok=True)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        for old_id in saved.replaced:
            _pdf_path(settings, current, old_id).unlink(missing_ok=True)
        return DocumentResponse(document_id=document_id, filename=filename, chunks=saved.chunks)

    @app.get("/v1/documents", response_model=DocumentListResponse)
    async def documents(current: str = Depends(user_id)) -> DocumentListResponse:
        """Список pdf этого пользователя. Фрагменты одного файла схлопнуты в одну строку."""
        rows = app.state.store.list_documents(current)
        return DocumentListResponse(
            documents=[
                DocumentItem(document_id=item.document_id, filename=item.filename, chunks=item.chunks)
                for item in rows
            ]
        )

    @app.get("/v1/documents/{document_id}/file")
    async def download_document(document_id: str, current: str = Depends(user_id)) -> FileResponse:
        """Отдаёт исходный pdf. Чужой id и отсутствующий файл — 404."""
        filename = app.state.store.filename_of(current, document_id)
        path = _pdf_path(settings, current, document_id)
        if filename is None or not path.is_file():
            raise HTTPException(status_code=404, detail="файл не найден")
        return FileResponse(path, media_type="application/pdf", filename=filename)

    @app.delete("/v1/documents/{document_id}", status_code=204)
    async def delete_document(document_id: str, current: str = Depends(user_id)) -> Response:
        """Снимает файл с диска и его фрагменты. Чужой документ выглядит как отсутствующий."""
        if not app.state.store.delete(current, document_id):
            raise HTTPException(status_code=404, detail="файл не найден")
        _pdf_path(settings, current, document_id).unlink(missing_ok=True)
        return Response(status_code=204)

    return app


def _models_for(settings: Settings) -> ModelsFor:
    """Один клиент на имя модели. Все ходят в один адрес LiteLLM."""
    api_key = settings.LLM_API_KEY.get_secret_value()
    base_url = settings.LLM_BASE_URL
    clients: dict[str, ChatOpenAI] = {}

    def models_for(model_name: str) -> ChatOpenAI:
        client = clients.get(model_name)
        if client is None:
            client = ChatOpenAI(
                model=model_name,
                base_url=base_url,
                api_key=api_key,
                temperature=0.6,
                max_retries=0,
                timeout=120,
            )
            clients[model_name] = client
        return client

    return models_for


@asynccontextmanager
async def _broker_session(broker: RabbitBroker, app: FastAPI, connect: bool) -> AsyncIterator[None]:
    if connect:
        await broker.start()
    app.state.rabbit_ok = True
    try:
        yield
    finally:
        app.state.rabbit_ok = False
        if connect:
            await broker.close()


def _subscribe(broker: RabbitBroker, app: FastAPI) -> None:
    """Подписывается на индексацию уже извлечённого текста.

    Сайт сюда ничего не шлёт: pdf принимается на /v1/documents.
    Сообщение в очередь по-прежнему может положить тест.
    """
    work = RabbitQueue(
        INDEX_QUEUE,
        queue_type=QueueType.QUORUM,
        durable=True,
        arguments={
            "x-delivery-limit": DELIVERY_LIMIT,
            "x-dead-letter-exchange": INDEX_DLX,
            "x-dead-letter-strategy": DEAD_LETTER_STRATEGY,
        },
    )
    dead = RabbitExchange(INDEX_DLX, type=ExchangeType.FANOUT, durable=True)
    dead_letters = RabbitQueue(INDEX_DLQ, durable=True)

    @broker.subscriber(work, ack_policy=AckPolicy.REJECT_ON_ERROR)
    async def index_document(message: IndexMessage) -> None:
        """Режет текст и считает векторы. Вызова с сайта нет."""
        saved = app.state.store.add(message.user_id, message.document_id, message.document_id, chunk_text(message.text))
        logger.info(
            "Документ %s пользователя %s разрезан на %s фрагментов",
            message.document_id,
            message.user_id,
            saved.chunks,
        )

    @broker.subscriber(dead_letters, dead, ack_policy=AckPolicy.ACK)
    async def drop_index(message: dict[str, object]) -> None:
        """Пишет в лог сообщение, которое очередь сняла после повторных ошибок."""
        logger.error("Документ снят с очереди: %s", message.get("document_id"))


def _pdf_path(settings: Settings, user_id: str, document_id: str) -> Path:
    return Path(settings.DATA_DIR) / user_id / f"{document_id}.pdf"


def _new_id() -> str:
    return str(uuid.uuid4())


def _frame(event: dict[str, object]) -> str:
    """Один кадр SSE: status, citation, delta, tool, done или error."""
    name = str(event.get("event") or "error")
    payload = {key: value for key, value in event.items() if key != "event"}
    body = json.dumps(payload, ensure_ascii=False)
    return f"event: {name}\ndata: {body}\n\n"

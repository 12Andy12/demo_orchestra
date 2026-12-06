import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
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
from demo_orchestra.llm import HttpLlm
from demo_orchestra.log_manager import logger
from demo_orchestra.orchestrator import Citation, Delta, Failed, Finished, Orchestrator, ToolUsed
from demo_orchestra.rag import Knowledge, chunk_text
from demo_orchestra.schemas import IndexMessage, ThreadView, TurnRequest
from demo_orchestra.store import MemoryStore
from demo_orchestra.tools import ToolRegistry, default_tools


def create_app(
    settings: Settings,
    llm: HttpLlm | None = None,
    store: MemoryStore | None = None,
    knowledge: Knowledge | None = None,
    tools: ToolRegistry | None = None,
    connect_broker: bool = True,
) -> FastAPI:
    """HTTP ходов диалога и слушатель очереди документов.

    Сайт ходит только в /v1/turns и /v1/threads. Очередь orchestra.index
    объявляется и слушается, но API сайта в неё ничего не публикует.
    """
    memory = store or MemoryStore()
    notes = knowledge or Knowledge()
    registry = tools or default_tools()
    model = llm or HttpLlm(settings.backend_urls(), settings.LLM_API_KEY.get_secret_value(), settings.LLM_MODEL)
    orchestra = Orchestrator(memory, notes, registry, model)
    broker = RabbitBroker(
        settings.RABBITMQ_URL,
        default_channel=Channel(prefetch_count=1),
        logger=logging.getLogger("demo_orchestra"),
    )
    _subscribe(broker, notes)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if not connect_broker:
            app.state.rabbit_ok = True
            yield
            return
        await broker.start()
        app.state.rabbit_ok = True
        yield
        app.state.rabbit_ok = False
        await broker.close()

    app = FastAPI(title="orchestra", lifespan=lifespan)
    app.state.store = memory
    app.state.knowledge = notes
    app.state.orchestra = orchestra
    app.state.broker = broker
    app.state.settings = settings
    app.state.rabbit_ok = False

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

    @app.post("/v1/turns")
    async def turn(body: TurnRequest, current: str = Depends(user_id)) -> StreamingResponse:
        stream = orchestra.turn(current, body.thread_id, body.text.strip())

        async def frames() -> AsyncIterator[str]:
            async for event in stream:
                yield _frame(event)

        return StreamingResponse(frames(), media_type="text/event-stream")

    @app.get("/v1/threads/{thread_id}", response_model=ThreadView)
    async def thread(thread_id: str, current: str = Depends(user_id)) -> ThreadView:
        try:
            return memory.view(current, thread_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="диалог не найден") from None

    return app


def _subscribe(broker: RabbitBroker, knowledge: Knowledge) -> None:
    """Подписывается на индексацию документов.

    Пока не используется сайтом: бэкенд публикует в RabbitMQ только письма.
    Сообщение в orchestra.index кладёт тест, не API.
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
        """Режет текст и кладёт фрагменты в память. Вызова с сайта нет."""
        saved = knowledge.add(message.user_id, message.document_id, chunk_text(message.text))
        logger.info("Документ %s пользователя %s разрезан на %s фрагментов", message.document_id, message.user_id, saved)

    @broker.subscriber(dead_letters, dead, ack_policy=AckPolicy.ACK)
    async def drop_index(message: dict[str, object]) -> None:
        """Пишет в лог сообщение, которое очередь сняла после повторных ошибок."""
        logger.error("Документ снят с очереди: %s", message.get("document_id"))


def _frame(event: object) -> str:
    """Один кадр SSE: citation, delta, tool, done или error."""
    if isinstance(event, Delta):
        payload = {"text": event.text}
        name = "delta"
    elif isinstance(event, Citation):
        payload = {"document_id": event.document_id, "text": event.text}
        name = "citation"
    elif isinstance(event, ToolUsed):
        payload = {"name": event.name, "arguments": event.arguments}
        name = "tool"
    elif isinstance(event, Finished):
        payload = {"thread_id": event.thread_id}
        name = "done"
    elif isinstance(event, Failed):
        payload = {"detail": event.detail}
        name = "error"
    else:
        payload = {"detail": "неизвестное событие"}
        name = "error"
    body = json.dumps(payload, ensure_ascii=False)
    return f"event: {name}\ndata: {body}\n\n"

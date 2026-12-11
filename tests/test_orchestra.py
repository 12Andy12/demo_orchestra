import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from faststream.rabbit import TestRabbitBroker
from langchain_core.embeddings import Embeddings
from pydantic import ConfigDict
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import SecretStr

from demo_orchestra.app import create_app
from demo_orchestra.graph import RunningTurns
from demo_orchestra.config import Settings
from demo_orchestra.constants import INDEX_QUEUE
from demo_orchestra.documents import chunk_text, pdf_text
from demo_orchestra.embeddings import RemoteE5Embeddings
from demo_orchestra.prompts import SYSTEM_PROMPT
from demo_orchestra.schemas import IndexMessage
from demo_orchestra.tools import echo, get_time
from demo_orchestra.vectors import MemoryChunkStore


class HashEmbeddings(Embeddings):
    """Вектор по словам. Совпадение слова даёт ненулевой косинус, остальное — ноль."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * 32
        for token in text.lower().replace("passage:", " ").replace("query:", " ").split():
            vector[hash(token) % 32] += 1.0
        return vector


class ScriptedChat(BaseChatModel):
    replies: list[AIMessage]
    seen: list[list[Any]]

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChat":
        return self

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages: list[Any], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        self.seen.append(messages)
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])

    async def _astream(self, messages: list[Any], stop: Any = None, run_manager: Any = None, **kwargs: Any):
        self.seen.append(messages)
        message = self.replies.pop(0)
        if message.tool_calls:
            yield ChatGenerationChunk(
                message=AIMessageChunk(content=message.content or "", tool_calls=message.tool_calls)
            )
            return
        text = str(message.content or "")
        mid = max(1, len(text) // 2) if len(text) > 1 else len(text)
        for part in (text[:mid], text[mid:]):
            if not part:
                continue
            yield ChatGenerationChunk(message=AIMessageChunk(content=part))


class WaitingChat(BaseChatModel):
    """Молчит, пока задачу хода не отменят."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    seen: list[list[Any]]
    started: asyncio.Event
    cancelled: asyncio.Event

    def bind_tools(self, tools: Any, **kwargs: Any) -> "WaitingChat":
        return self

    @property
    def _llm_type(self) -> str:
        return "waiting"

    def _generate(self, messages: list[Any], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        raise RuntimeError("только поток")

    async def _astream(self, messages: list[Any], stop: Any = None, run_manager: Any = None, **kwargs: Any):
        self.seen.append(messages)
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        yield ChatGenerationChunk(message=AIMessageChunk(content=""))


def test_chunk_text_splits_a_long_document() -> None:
    parts = chunk_text("а" * 1200, size=500)
    assert parts == ["а" * 500, "а" * 500, "а" * 200]
    assert chunk_text("   ") == []
    words = chunk_text("навыки " * 80, size=30)
    assert words
    assert all(" " not in part or not part.endswith(" ") for part in words)
    assert all(not part.startswith(" ") for part in words)
    assert "навык" in "".join(words)


def test_echo_and_get_time() -> None:
    assert echo.invoke({"text": "привет"}) == "привет"
    assert str(get_time.invoke({})).endswith("Z")


def test_model_allowlist_parses_labels_and_skips_duplicates() -> None:
    settings = _settings(LLM_MODELS="qwen|Qwen, qwen|Other, gpt-4o-mini|GPT, ,local")
    assert [(item.id, item.label) for item in settings.models()] == [
        ("qwen", "Qwen"),
        ("gpt-4o-mini", "GPT"),
        ("local", "local"),
    ]


def test_default_model_must_be_listed() -> None:
    with pytest.raises(ValueError):
        _settings(LLM_MODEL="missing")


def test_e5_prefixes_queries_and_passages(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    class Response:
        status_code = 200

        def json(self) -> dict[str, object]:
            return {"data": [{"index": 0, "embedding": [0.1, 0.2]}]}

    def fake_post(url: str, json: dict[str, object], headers: dict[str, str], timeout: float) -> Response:
        seen["url"] = url
        seen["input"] = json["input"]
        seen["auth"] = headers["Authorization"]
        return Response()

    monkeypatch.setattr(httpx, "post", fake_post)
    embedder = RemoteE5Embeddings("http://embed", "secret", "intfloat/multilingual-e5-small")
    assert embedder.embed_query("привет") == [0.1, 0.2]
    assert seen["input"] == ["query: привет"]
    embedder.embed_documents(["абзац"])
    assert seen["input"] == ["passage: абзац"]
    assert seen["url"] == "http://embed/embeddings"
    assert seen["auth"] == "Bearer secret"


def test_turn_puts_the_system_prompt_first_and_runs_echo() -> None:
    chat = ScriptedChat(
        replies=[
            AIMessage(content="", tool_calls=[{"name": "echo", "args": {"text": "да"}, "id": "call-1"}]),
            AIMessage(content="готово"),
        ],
        seen=[],
    )
    store = MemoryChunkStore(HashEmbeddings())
    store.add("user-1", "note-1", "note.txt", ["тестовый инструмент называется echo"])
    app = _app(chat, store)

    async def run():
        return [event async for event in _events(app, "user-1", None, "верни да через echo")]

    events = asyncio.run(run())
    assert any(event["event"] == "citation" and "echo" in str(event["text"]) for event in events)
    tool = next(event for event in events if event["event"] == "tool")
    assert tool["name"] == "echo"
    assert tool["arguments"] == {"text": "да"}
    assert "".join(str(event["text"]) for event in events if event["event"] == "delta") == "готово"
    assert events[0]["event"] == "status"
    assert events[0]["status"] == "running"
    assert events[0]["turn_id"]
    assert events[-2] == {"event": "status", "status": "done"}
    assert events[-1]["event"] == "done"
    assert isinstance(chat.seen[0][0], type(chat.seen[0][0]))
    assert str(chat.seen[0][0].content).startswith(SYSTEM_PROMPT.strip())
    assert "echo" in str(chat.seen[0][0].content)
    assert chat.seen[1][-1].content == "да"


def test_unknown_thread_is_an_error_event() -> None:
    app = _app(ScriptedChat(replies=[], seen=[]), MemoryChunkStore(HashEmbeddings()))

    async def run():
        return [event async for event in _events(app, "user-1", "missing", "привет")]

    events = asyncio.run(run())
    assert events == [
        {"event": "status", "status": "error"},
        {"event": "error", "detail": "диалог не найден"},
    ]


def test_model_failure_is_an_error_status() -> None:
    app = _app(ScriptedChat(replies=[], seen=[]), MemoryChunkStore(HashEmbeddings()))

    async def run():
        return [event async for event in _events(app, "user-1", None, "привет")]

    events = asyncio.run(run())
    assert events[0]["event"] == "status"
    assert events[0]["status"] == "running"
    assert [event["event"] for event in events] == ["status", "status", "error"]
    assert events[1] == {"event": "status", "status": "error"}
    assert events[2] == {"event": "error", "detail": "модель недоступна"}


def test_cancel_is_idempotent_until_the_turn_finishes() -> None:
    turns = RunningTurns()
    turn_id = turns.start("user-1")
    assert turns.cancel("user-1", turn_id)
    assert turns.cancel("user-1", turn_id)
    assert not turns.cancel("user-2", turn_id)
    turns.finish(turn_id)
    assert not turns.cancel("user-1", turn_id)


def test_index_queue_makes_the_document_searchable() -> None:
    store = MemoryChunkStore(HashEmbeddings())
    app = _app(ScriptedChat(replies=[], seen=[]), store)

    async def run() -> None:
        async with TestRabbitBroker(app.state.broker, connect_only=False) as broker:
            await broker.publish(
                IndexMessage(user_id="user-1", document_id="note-1", text="котлеты и пюре").model_dump(),
                INDEX_QUEUE,
            )

    asyncio.run(run())
    found = store.search("user-1", "где котлеты")
    assert any(document.metadata["document_id"] == "note-1" for document in found)
    assert store.search("user-2", "где котлеты") == []


def test_pdf_text_reads_a_text_layer() -> None:
    text = pdf_text(_tiny_pdf("cutlets and mash"))
    assert "cutlets" in text


def test_http_turn_requires_the_service_token_and_streams_events() -> None:
    chat = ScriptedChat(replies=[AIMessage(content="привет")], seen=[])
    app = _app(chat, MemoryChunkStore(HashEmbeddings()), connect_broker=False)
    headers = {"X-Service-Token": "service-secret", "X-User-Id": "user-1"}

    async def run() -> tuple[int, str, int]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://orchestra") as client:
            denied = await client.post("/v1/turns", json={"text": "привет"})
            response = await client.post("/v1/turns", headers=headers, json={"text": "привет"})
            return denied.status_code, response.text, response.status_code

    denied, body, status = asyncio.run(run())
    assert denied == 422
    assert status == 200
    assert "event: status" in body
    assert '"status": "running"' in body
    assert "event: delta" in body
    assert '"status": "done"' in body
    assert "event: done" in body
    assert SYSTEM_PROMPT.strip() in str(chat.seen[0][0].content)


def test_http_upload_indexes_a_pdf() -> None:
    store = MemoryChunkStore(HashEmbeddings())
    app = _app(ScriptedChat(replies=[], seen=[]), store, connect_broker=False)
    headers = {"X-Service-Token": "service-secret", "X-User-Id": "user-1"}

    async def run() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://orchestra") as client:
            return await client.post(
                "/v1/documents",
                headers=headers,
                files={"file": ("notes.pdf", _tiny_pdf("cutlets and mash"), "application/pdf")},
            )

    response = asyncio.run(run())
    assert response.status_code == 200
    body = response.json()
    assert body["chunks"] >= 1
    assert store.search("user-1", "cutlets")
    assert store.search("user-2", "cutlets") == []


def test_same_filename_replaces_the_previous_copy() -> None:
    store = MemoryChunkStore(HashEmbeddings())
    first = store.add("user-1", "old", "notes.pdf", ["старые котлеты"])
    second = store.add("user-1", "new", "notes.pdf", ["новое пюре"])
    assert first.replaced == ()
    assert second.replaced == ("old",)
    assert store.search("user-1", "котлеты") == []
    found = store.search("user-1", "пюре")
    assert [item.metadata["document_id"] for item in found] == ["new"]
    store.add("user-2", "keep", "notes.pdf", ["старые котлеты"])
    assert any(item.metadata["document_id"] == "keep" for item in store.search("user-2", "котлеты"))


def test_search_skips_a_second_copy_of_the_same_passage() -> None:
    store = MemoryChunkStore(HashEmbeddings())
    intro = "Костин Андрей опыт мейнтейнер продуктов компании " * 2
    store.add("user-1", "old", "resume-v1.pdf", [intro + "ре"])
    store.add("user-1", "new", "resume-v2.pdf", [intro + "и"])
    store.add("user-1", "skills", "skills.pdf", ["PostgreSQL Redis Modbus датчики"])
    found = store.search("user-1", "Костин Андрей опыт мейнтейнер PostgreSQL", limit=3)
    ids = [item.metadata["document_id"] for item in found]
    assert "skills" in ids
    assert len([item for item in ids if item in {"old", "new"}]) == 1


def test_http_reupload_deletes_the_previous_pdf() -> None:
    store = MemoryChunkStore(HashEmbeddings())
    app = _app(ScriptedChat(replies=[], seen=[]), store, connect_broker=False)
    headers = {"X-Service-Token": "service-secret", "X-User-Id": "user-1"}

    async def upload(text: str) -> dict[str, object]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://orchestra") as client:
            response = await client.post(
                "/v1/documents",
                headers=headers,
                files={"file": ("notes.pdf", _tiny_pdf(text), "application/pdf")},
            )
        assert response.status_code == 200
        body = response.json()
        assert isinstance(body, dict)
        return body

    async def run() -> tuple[dict[str, object], dict[str, object]]:
        return await upload("old cutlets"), await upload("new mash")

    first, second = asyncio.run(run())
    folder = Path("data/test-pdfs/user-1")
    assert not (folder / f"{first['document_id']}.pdf").exists()
    assert (folder / f"{second['document_id']}.pdf").exists()
    assert store.search("user-1", "cutlets") == []
    assert store.search("user-1", "mash")


def test_http_lists_and_deletes_only_the_owners_file() -> None:
    store = MemoryChunkStore(HashEmbeddings())
    store.add("user-1", "doc-1", "notes.pdf", ["котлеты", "пюре"])
    store.add("user-2", "doc-2", "secret.pdf", ["чужой текст"])
    app = _app(ScriptedChat(replies=[], seen=[]), store, connect_broker=False)
    headers = {"X-Service-Token": "service-secret", "X-User-Id": "user-1"}

    async def run() -> tuple[int, list[dict[str, object]], int, int]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://orchestra") as client:
            listed = await client.get("/v1/documents", headers=headers)
            denied = await client.delete("/v1/documents/doc-2", headers=headers)
            deleted = await client.delete("/v1/documents/doc-1", headers=headers)
            again = await client.get("/v1/documents", headers=headers)
        body = listed.json()
        documents = body["documents"] if isinstance(body, dict) else []
        return listed.status_code, documents, denied.status_code, deleted.status_code

    status, documents, denied, deleted = asyncio.run(run())
    assert status == 200
    assert documents == [{"document_id": "doc-1", "filename": "notes.pdf", "chunks": 2}]
    assert denied == 404
    assert deleted == 204
    assert store.list_documents("user-1") == []
    assert store.list_documents("user-2")[0].document_id == "doc-2"


def test_http_downloads_only_the_owners_pdf() -> None:
    store = MemoryChunkStore(HashEmbeddings())
    store.add("user-1", "doc-1", "заметки.pdf", ["котлеты"])
    folder = Path("data/test-pdfs/user-1")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "doc-1.pdf").write_bytes(b"%PDF-1.4 notes")
    app = _app(ScriptedChat(replies=[], seen=[]), store, connect_broker=False)
    own = {"X-Service-Token": "service-secret", "X-User-Id": "user-1"}
    other = {"X-Service-Token": "service-secret", "X-User-Id": "user-2"}

    async def run() -> tuple[int, bytes, str, int]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://orchestra") as client:
            denied = await client.get("/v1/documents/doc-1/file", headers=other)
            loaded = await client.get("/v1/documents/doc-1/file", headers=own)
        disposition = loaded.headers.get("content-disposition", "")
        return denied.status_code, loaded.content, disposition, loaded.status_code

    denied, body, disposition, status = asyncio.run(run())
    assert denied == 404
    assert status == 200
    assert body.startswith(b"%PDF")
    assert "filename" in disposition


def test_cancel_stops_a_running_turn() -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()
    chat = WaitingChat(seen=[], started=started, cancelled=cancelled)
    app = _app(chat, MemoryChunkStore(HashEmbeddings()), connect_broker=False)
    owner = {"X-Service-Token": "service-secret", "X-User-Id": "user-1"}
    other = {"X-Service-Token": "service-secret", "X-User-Id": "user-2"}

    async def run() -> str:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://orchestra") as client:
            missing = await client.post("/v1/turns/missing/cancel", headers=owner)
            assert missing.status_code == 404
            turn = asyncio.create_task(client.post("/v1/turns", headers=owner, json={"text": "привет"}))
            await asyncio.wait_for(started.wait(), timeout=2)
            turn_id = next(iter(app.state.turns._turns))
            denied = await client.post(f"/v1/turns/{turn_id}/cancel", headers=other)
            assert denied.status_code == 404
            stopped = await client.post(f"/v1/turns/{turn_id}/cancel", headers=owner)
            assert stopped.status_code == 204
            response = await asyncio.wait_for(turn, timeout=2)
        return response.text

    body = asyncio.run(run())
    assert "event: status" in body
    assert '"status": "running"' in body
    assert '"status": "cancelled"' in body
    assert "event: done" not in body
    assert cancelled.is_set()


def test_closing_the_stream_stops_the_model() -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()
    chat = WaitingChat(seen=[], started=started, cancelled=cancelled)
    app = _app(chat, MemoryChunkStore(HashEmbeddings()), connect_broker=False)

    async def run() -> None:
        from demo_orchestra.graph import stream_turn

        stream = stream_turn(app.state.graph, app.state.threads, app.state.turns, "user-1", None, "привет")
        first = await anext(stream)
        assert first["status"] == "running"
        await asyncio.wait_for(started.wait(), timeout=2)
        await stream.aclose()
        await asyncio.wait_for(cancelled.wait(), timeout=2)

    asyncio.run(run())


def test_placeholder_secret_is_rejected() -> None:
    with pytest.raises(ValueError):
        _settings(SERVICE_TOKEN=SecretStr("change-me"))


def test_models_for_reuses_one_client_per_name() -> None:
    from demo_orchestra.app import _models_for

    settings = _settings(LLM_BASE_URL="http://litellm:4000/v1/")
    factory = _models_for(settings)
    first = factory("qwen")
    other = factory("gpt-4o-mini")
    assert factory("qwen") is first
    assert other is not first
    assert first.model_name == "qwen"
    assert other.model_name == "gpt-4o-mini"
    assert str(first.openai_api_base).rstrip("/") == "http://litellm:4000/v1"


def test_http_lists_models_and_rejects_an_unknown_one() -> None:
    seen: list[str] = []
    chat = ScriptedChat(replies=[AIMessage(content="ок")], seen=[])

    def models_for(model_name: str) -> ScriptedChat:
        seen.append(model_name)
        return chat

    app = create_app(
        _settings(),
        models_for=models_for,
        store=MemoryChunkStore(HashEmbeddings()),
        connect_broker=False,
    )
    headers = {"X-Service-Token": "service-secret", "X-User-Id": "user-1"}

    async def run() -> tuple[int, dict[str, object], int, int, int]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://orchestra") as client:
            listed = await client.get("/v1/models", headers=headers)
            denied = await client.get("/v1/models")
            unknown = await client.post("/v1/turns", headers=headers, json={"text": "привет", "model": "claude"})
            default = await client.post("/v1/turns", headers=headers, json={"text": "привет", "model": "  "})
        body = listed.json()
        assert isinstance(body, dict)
        return listed.status_code, body, denied.status_code, unknown.status_code, default.status_code

    status, body, denied, unknown, default = asyncio.run(run())
    assert denied == 422
    assert status == 200
    assert body["default"] == "qwen"
    assert body["models"] == [
        {"id": "qwen", "label": "Qwen"},
        {"id": "openai/gpt-5-mini", "label": "ChatGPT"},
        {"id": "deepseek/deepseek-v4.1-flash", "label": "DeepSeek"},
        {"id": "google/gemini-4-hydrogen", "label": "Gemini"},
    ]
    assert unknown == 422
    assert default == 200
    assert seen == ["qwen"]


def test_http_turn_uses_the_requested_model() -> None:
    seen: list[str] = []
    chat = ScriptedChat(replies=[AIMessage(content="ок")], seen=[])

    def models_for(model_name: str) -> ScriptedChat:
        seen.append(model_name)
        return chat

    app = create_app(
        _settings(),
        models_for=models_for,
        store=MemoryChunkStore(HashEmbeddings()),
        connect_broker=False,
    )
    headers = {"X-Service-Token": "service-secret", "X-User-Id": "user-1"}

    async def run() -> int:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://orchestra") as client:
            response = await client.post(
                "/v1/turns",
                headers=headers,
                json={"text": "привет", "model": "openai/gpt-5-mini"},
            )
        return response.status_code

    assert asyncio.run(run()) == 200
    assert seen == ["openai/gpt-5-mini"]


def _app(chat: BaseChatModel, store: MemoryChunkStore, connect_broker: bool = True) -> FastAPI:
    return create_app(
        _settings(),
        models_for=lambda model_name: chat,
        store=store,
        connect_broker=connect_broker,
    )


async def _events(app: FastAPI, user_id: str, thread_id: str | None, text: str):
    from demo_orchestra.graph import stream_turn

    async for event in stream_turn(app.state.graph, app.state.threads, app.state.turns, user_id, thread_id, text):
        yield event


def _settings(**overrides: object) -> Settings:
    payload = {
        "RABBITMQ_URL": "amqp://guest:guest@localhost:5672/",
        "SERVICE_TOKEN": SecretStr("service-secret"),
        "LLM_BASE_URL": "http://127.0.0.1:4000/v1",
        "LLM_API_KEY": SecretStr("llm-secret"),
        "LLM_MODEL": "qwen",
        "LLM_MODELS": (
            "qwen|Qwen,"
            "openai/gpt-5-mini|ChatGPT,"
            "deepseek/deepseek-v4.1-flash|DeepSeek,"
            "google/gemini-4-hydrogen|Gemini"
        ),
        "DATA_DIR": "data/test-pdfs",
    }
    payload.update(overrides)
    return Settings.model_validate(payload)


def _tiny_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 36 72 Td ({text}) Tj ET".encode()
    objects = [
        b"1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj\n",
        b"2 0 obj<< /Type /Pages /Count 1 /Kids [3 0 R] >>endobj\n",
        b"3 0 obj<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>endobj\n",
        f"4 0 obj<< /Length {len(stream)} >>stream\n".encode() + stream + b"\nendstream\nendobj\n",
        b"5 0 obj<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>endobj\n",
    ]
    body = b"%PDF-1.4\n" + b"".join(objects)
    xref = b"xref\n0 6\n0000000000 65535 f \n"
    offset = len(b"%PDF-1.4\n")
    parts = []
    for item in objects:
        parts.append(f"{offset:010d} 00000 n \n".encode())
        offset += len(item)
    xref += b"".join(parts)
    start = len(body)
    trailer = f"trailer<< /Size 6 /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()
    return body + xref + trailer

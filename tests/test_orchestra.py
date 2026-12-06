import asyncio

import httpx
import pytest
from faststream.rabbit import TestRabbitBroker
from pydantic import SecretStr

from demo_orchestra.app import create_app
from demo_orchestra.config import Settings
from demo_orchestra.constants import INDEX_QUEUE
from demo_orchestra.llm import LlmDelta, LlmToolCall, events_from_payloads, pick_backends
from demo_orchestra.orchestrator import Citation, Delta, Finished, ToolUsed, build_messages
from demo_orchestra.prompts import SYSTEM_PROMPT
from demo_orchestra.rag import DEMO_NOTE, Chunk, Knowledge, chunk_text, search_notes
from demo_orchestra.schemas import IndexMessage
from demo_orchestra.tools import echo, get_time


class ScriptedLlm:
    def __init__(self, rounds: list[list[object]]) -> None:
        self.rounds = rounds
        self.seen: list[list[dict[str, object]]] = []

    async def stream(self, messages, tools, thread_id):
        self.seen.append(messages)
        for event in self.rounds.pop(0):
            yield event


def test_system_prompt_leads_and_notes_stay_out_of_the_user_message() -> None:
    notes = [Chunk(user_id="", document_id="demo", text=DEMO_NOTE)]
    messages = build_messages([("user", "что такое echo?")], notes)

    assert messages[0]["role"] == "system"
    assert str(messages[0]["content"]).startswith(SYSTEM_PROMPT.strip())
    assert DEMO_NOTE in str(messages[0]["content"])
    assert messages[1] == {"role": "user", "content": "что такое echo?"}


def test_search_notes_finds_the_demo_note_by_a_word() -> None:
    found = search_notes("как называется echo", [Chunk("", "demo", DEMO_NOTE)])
    assert found and found[0].document_id == "demo"
    assert search_notes("погода в городе", [Chunk("", "demo", DEMO_NOTE)]) == []


def test_chunk_text_splits_a_long_document() -> None:
    parts = chunk_text("а" * 1200, size=500)
    assert parts == ["а" * 500, "а" * 500, "а" * 200]
    assert chunk_text("   ") == []


def test_echo_and_get_time() -> None:
    assert echo("привет") == "привет"
    assert get_time().endswith("Z")


def test_same_thread_sticks_to_the_same_backend() -> None:
    urls = ["http://a/v1", "http://b/v1"]
    assert pick_backends(urls, "thread-1") == pick_backends(urls, "thread-1")
    assert pick_backends([], "thread-1") == []


def test_stream_payloads_join_a_split_tool_call() -> None:
    async def payloads():
        yield {"choices": [{"delta": {"content": "сейчас "}}]}
        yield {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "id": "call-1", "function": {"name": "echo", "arguments": ""}}
                        ]
                    }
                }
            ]
        }
        yield {
            "choices": [
                {
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"text": "да"}'}}]},
                    "finish_reason": "tool_calls",
                }
            ]
        }

    async def collect():
        return [event async for event in events_from_payloads(payloads())]

    events = asyncio.run(collect())
    assert events[0].text == "сейчас "
    assert events[1].name == "echo"
    assert events[1].arguments == '{"text": "да"}'


def test_turn_sends_the_system_prompt_then_runs_echo() -> None:
    llm = ScriptedLlm(
        [
            [LlmToolCall("call-1", "echo", '{"text": "да"}')],
            [LlmDelta("готово")],
        ]
    )
    app = create_app(_settings(), llm=llm)
    orchestra = app.state.orchestra

    async def run():
        return [event async for event in orchestra.turn("user-1", None, "верни да через echo")]

    events = asyncio.run(run())
    assert any(isinstance(event, Citation) for event in events)
    tool = next(event for event in events if isinstance(event, ToolUsed))
    assert tool.name == "echo"
    assert tool.arguments == {"text": "да"}
    assert any(isinstance(event, Delta) and event.text == "готово" for event in events)
    assert isinstance(events[-1], Finished)
    assert llm.seen[0][0]["role"] == "system"
    assert SYSTEM_PROMPT.strip() in str(llm.seen[0][0]["content"])
    assert llm.seen[1][-1]["content"] == "да"


def test_unknown_thread_is_an_error_event() -> None:
    app = create_app(_settings(), llm=ScriptedLlm([]))

    async def run():
        return [event async for event in app.state.orchestra.turn("user-1", "missing", "привет")]

    events = asyncio.run(run())
    assert events[0].detail == "диалог не найден"


def test_index_queue_makes_the_document_searchable() -> None:
    app = create_app(_settings(), llm=ScriptedLlm([]))
    knowledge = app.state.knowledge

    async def run() -> None:
        async with TestRabbitBroker(app.state.broker, connect_only=False) as broker:
            await broker.publish(
                IndexMessage(user_id="user-1", document_id="note-1", text="котлеты и пюре").model_dump(),
                INDEX_QUEUE,
            )

    asyncio.run(run())
    found = knowledge.search("user-1", "где котлеты")
    assert any(chunk.document_id == "note-1" for chunk in found)
    assert knowledge.search("user-2", "где котлеты") == [] or all(
        chunk.document_id != "note-1" for chunk in knowledge.search("user-2", "где котлеты")
    )


def test_http_turn_requires_the_service_token_and_streams_events() -> None:
    llm = ScriptedLlm([[LlmDelta("привет")]])
    app = create_app(_settings(), llm=llm, connect_broker=False)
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
    assert "event: delta" in body
    assert "event: done" in body
    assert SYSTEM_PROMPT.strip() in str(llm.seen[0][0]["content"])


def test_placeholder_secret_is_rejected() -> None:
    with pytest.raises(ValueError):
        _settings(SERVICE_TOKEN=SecretStr("change-me"))


def _settings(**overrides: object) -> Settings:
    payload = {
        "RABBITMQ_URL": "amqp://guest:guest@localhost:5672/",
        "SERVICE_TOKEN": SecretStr("service-secret"),
        "LLM_BACKENDS": "http://127.0.0.1:8010/v1",
        "LLM_API_KEY": SecretStr("llm-secret"),
        "LLM_MODEL": "qwen",
    }
    payload.update(overrides)
    return Settings.model_validate(payload)

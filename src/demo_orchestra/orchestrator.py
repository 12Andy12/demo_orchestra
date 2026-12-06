import json
from collections.abc import AsyncIterator

from demo_orchestra.constants import MAX_TOOL_STEPS
from demo_orchestra.llm import HttpLlm, LlmDelta, LlmError, LlmToolCall
from demo_orchestra.prompts import SYSTEM_PROMPT
from demo_orchestra.rag import Chunk, Knowledge
from demo_orchestra.store import MemoryStore
from demo_orchestra.tools import ToolRegistry


class Delta:
    def __init__(self, text: str) -> None:
        self.text = text


class Citation:
    def __init__(self, document_id: str, text: str) -> None:
        self.document_id = document_id
        self.text = text


class ToolUsed:
    def __init__(self, name: str, arguments: dict[str, object]) -> None:
        self.name = name
        self.arguments = arguments


class Finished:
    def __init__(self, thread_id: str) -> None:
        self.thread_id = thread_id


class Failed:
    def __init__(self, detail: str) -> None:
        self.detail = detail


Event = Delta | Citation | ToolUsed | Finished | Failed


def build_messages(history: list[tuple[str, str]], notes: list[Chunk]) -> list[dict[str, object]]:
    """Системный промпт всегда первый. Фрагменты дописываются к нему, не к реплике пользователя."""
    system = SYSTEM_PROMPT.strip()
    if notes:
        lines = "\n".join(f"[{note.document_id}] {note.text}" for note in notes)
        system = f"{system}\n\nФрагменты документов:\n{lines}"
    messages: list[dict[str, object]] = [{"role": "system", "content": system}]
    messages.extend({"role": role, "content": content} for role, content in history)
    return messages


class Orchestrator:
    """Один ход: поиск фрагментов, поток модели, до трёх кругов вызова инструментов.

    В тред пишутся только реплики пользователя и итоговый текст ассистента.
    Следы инструментов в историю не попадают и после перезагрузки страницы не видны.
    """

    def __init__(self, store: MemoryStore, knowledge: Knowledge, tools: ToolRegistry, llm: HttpLlm) -> None:
        self._store = store
        self._knowledge = knowledge
        self._tools = tools
        self._llm = llm

    async def turn(self, user_id: str, thread_id: str | None, text: str) -> AsyncIterator[Event]:
        try:
            thread = self._store.open(user_id, thread_id)
        except KeyError:
            yield Failed("диалог не найден")
            return
        self._store.add(thread, "user", text)
        notes = self._knowledge.search(user_id, text)
        for note in notes:
            yield Citation(note.document_id, note.text)
        messages = build_messages(
            [(item.role, item.content) for item in self._store.history(thread)],
            notes,
        )
        for _step in range(MAX_TOOL_STEPS):
            answer: list[str] = []
            calls: list[LlmToolCall] = []
            try:
                async for event in self._llm.stream(messages, self._tools.schemas(), thread.id):
                    if isinstance(event, LlmDelta):
                        answer.append(event.text)
                        yield Delta(event.text)
                    elif isinstance(event, LlmToolCall):
                        calls.append(event)
            except LlmError as exc:
                yield Failed(str(exc))
                return
            if not calls:
                self._store.add(thread, "assistant", "".join(answer))
                yield Finished(thread.id)
                return
            messages.append(_assistant_calls("".join(answer), calls))
            for call in calls:
                arguments = _arguments(call.arguments)
                yield ToolUsed(call.name, arguments)
                result = self._tools.call(call.name, arguments)
                messages.append({"role": "tool", "tool_call_id": call.call_id, "content": result})
        yield Failed("слишком много вызовов инструментов")


def _assistant_calls(content: str, calls: list[LlmToolCall]) -> dict[str, object]:
    return {
        "role": "assistant",
        "content": content or None,
        "tool_calls": [
            {
                "id": call.call_id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments or "{}"},
            }
            for call in calls
        ],
    }


def _arguments(raw: str) -> dict[str, object]:
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    if isinstance(parsed, dict):
        return parsed
    return {}

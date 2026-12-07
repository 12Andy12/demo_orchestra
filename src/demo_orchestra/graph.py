"""Ход диалога как граф LangGraph: поиск фрагментов, ответ модели, вызов инструментов."""

from collections.abc import AsyncIterator, Callable, Sequence
from typing import Annotated, Any

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from demo_orchestra.constants import HISTORY_LIMIT, MAX_TOOL_STEPS, RETRIEVAL_LIMIT
from demo_orchestra.embeddings import EmbedError
from demo_orchestra.log_manager import logger
from demo_orchestra.prompts import SYSTEM_PROMPT
from demo_orchestra.tools import TOOLS
from demo_orchestra.vectors import ChunkStore, ThreadDirectory

ModelsFor = Callable[[str], Sequence[BaseChatModel]]


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    citations: list[dict[str, str]]


def build_graph(models_for: ModelsFor, store: ChunkStore, checkpointer: BaseCheckpointSaver[Any]) -> Any:
    """Собирает граф. Память треда держит checkpointer, фрагменты — store."""

    async def retrieve(state: State, config: RunnableConfig) -> dict[str, object]:
        writer = get_stream_writer()
        configurable = config.get("configurable") or {}
        user_id = str(configurable["user_id"])
        query = _last_human(state["messages"])
        try:
            documents = store.search(user_id, query, RETRIEVAL_LIMIT)
        except EmbedError:
            logger.warning("Поиск фрагментов пропущен: эмбеддинги недоступны")
            documents = []
        citations: list[dict[str, str]] = []
        for document in documents:
            item = {
                "document_id": str(document.metadata.get("document_id", "")),
                "filename": str(document.metadata.get("filename", "")),
                "text": document.page_content,
            }
            citations.append(item)
            writer(
                {
                    "event": "citation",
                    "document_id": item["filename"] or item["document_id"],
                    "text": item["text"],
                }
            )
        return {"citations": citations}

    async def agent(state: State, config: RunnableConfig) -> dict[str, object]:
        writer = get_stream_writer()
        configurable = config.get("configurable") or {}
        thread_id = str(configurable["thread_id"])
        prompt = [SystemMessage(content=_system(state.get("citations") or []))]
        prompt.extend(_tail(state["messages"]))
        last_error: Exception | None = None
        for model in models_for(thread_id):
            try:
                gathered: AIMessageChunk | None = None
                async for chunk in model.bind_tools(TOOLS).astream(prompt, config):
                    text = _chunk_text(chunk)
                    if text:
                        writer({"event": "delta", "text": text})
                    gathered = chunk if gathered is None else gathered + chunk
                if gathered is None:
                    return {"messages": [AIMessage(content="")]}
                return {"messages": [_message(gathered)]}
            except Exception as exc:
                last_error = exc
                logger.warning("Нода модели не ответила: %s", exc)
        raise RuntimeError("модель недоступна") from last_error

    async def run_tools(state: State) -> dict[str, object]:
        writer = get_stream_writer()
        last = state["messages"][-1]
        calls = getattr(last, "tool_calls", []) or []
        by_name = {item.name: item for item in TOOLS}
        messages: list[ToolMessage] = []
        for call in calls:
            name = str(call["name"])
            arguments = call.get("args") or {}
            writer({"event": "tool", "name": name, "arguments": arguments})
            tool = by_name.get(name)
            if tool is None:
                result = f"неизвестный инструмент: {name}"
            else:
                result = str(await tool.ainvoke(arguments))
            messages.append(ToolMessage(content=result, tool_call_id=str(call["id"])))
        return {"messages": messages}

    def route(state: State) -> str:
        last = state["messages"][-1]
        if not getattr(last, "tool_calls", None):
            return "end"
        previous = sum(1 for item in state["messages"][:-1] if getattr(item, "tool_calls", None))
        if previous >= MAX_TOOL_STEPS:
            return "end"
        return "tools"

    graph = StateGraph(State)
    graph.add_node("retrieve", retrieve)
    graph.add_node("agent", agent)
    graph.add_node("tools", run_tools)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", "end": END})
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer)


async def stream_turn(
    graph: Any,
    threads: ThreadDirectory,
    user_id: str,
    thread_id: str | None,
    text: str,
) -> AsyncIterator[dict[str, object]]:
    """Один ход. События: citation, delta, tool, done, error."""
    try:
        thread_id = threads.open(user_id, thread_id)
    except KeyError:
        yield {"event": "error", "detail": "диалог не найден"}
        return
    config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}
    try:
        async for item in graph.astream(
            {"messages": [HumanMessage(content=text)], "citations": []},
            config,
            stream_mode="custom",
        ):
            if isinstance(item, dict):
                yield item
    except Exception as exc:
        logger.exception("Ход диалога не выполнен")
        detail = "модель недоступна" if _model_down(exc) else "ход не выполнен"
        yield {"event": "error", "detail": detail}
        return
    yield {"event": "done", "thread_id": thread_id}


async def read_thread(graph: Any, threads: ThreadDirectory, user_id: str, thread_id: str) -> list[dict[str, str]]:
    threads.open(user_id, thread_id)
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id, "user_id": user_id}})
    messages: list[dict[str, str]] = []
    for item in snapshot.values.get("messages", []):
        if isinstance(item, HumanMessage):
            messages.append({"role": "user", "content": _as_text(item.content)})
        elif isinstance(item, AIMessage):
            text = _as_text(item.content)
            if text:
                messages.append({"role": "assistant", "content": text})
    return messages


def _model_down(exc: BaseException) -> bool:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if str(current) == "модель недоступна":
            return True
        current = current.__cause__ or current.__context__
    return False


def _system(citations: list[dict[str, str]]) -> str:
    system = SYSTEM_PROMPT.strip()
    if not citations:
        return system
    lines = "\n".join(
        f"[{item['filename'] or item['document_id']}] {item['text']}" for item in citations
    )
    return f"{system}\n\nФрагменты документов:\n{lines}"


def _last_human(messages: list[AnyMessage]) -> str:
    for item in reversed(messages):
        if isinstance(item, HumanMessage):
            return _as_text(item.content)
    return ""


def _tail(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Последние реплики. Не отрезает ответ инструмента от вызова, который его породил."""
    if len(messages) <= HISTORY_LIMIT:
        return list(messages)
    start = len(messages) - HISTORY_LIMIT
    while start > 0 and isinstance(messages[start], ToolMessage):
        start -= 1
    return list(messages[start:])


def _chunk_text(chunk: AIMessageChunk) -> str:
    return _as_text(chunk.content)


def _message(chunk: AIMessageChunk) -> AIMessage:
    return AIMessage(
        content=_as_text(chunk.content),
        tool_calls=list(chunk.tool_calls or []),
        id=chunk.id,
    )


def _as_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)
    return ""

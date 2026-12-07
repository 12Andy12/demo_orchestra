"""Инструменты модели. Сейчас это тестовые функции, позже сюда встанет клиент MCP."""

from datetime import UTC, datetime

from langchain_core.tools import tool


@tool
def echo(text: str) -> str:
    """Возвращает переданный текст без изменений. Тестовый инструмент."""
    return text


@tool
def get_time() -> str:
    """Возвращает текущее время в UTC. Тестовый инструмент."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


TOOLS = [echo, get_time]

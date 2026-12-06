from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any


def echo(text: str) -> str:
    """Тестовый инструмент: возвращает переданный текст."""
    return text


def get_time() -> str:
    """Тестовый инструмент: текущее время в UTC."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class ToolRegistry:
    """Инструменты, которые модель может вызвать.

    Сейчас функции живут в процессе. Позже тот же интерфейс закроет клиент MCP:
    schemas() отдаёт список модели, call() выполняет вызов на сервере MCP.
    """

    def __init__(self) -> None:
        self._handlers: dict[str, Callable[..., str]] = {}
        self._schemas: list[dict[str, Any]] = []

    def register(self, name: str, description: str, parameters: dict[str, Any], handler: Callable[..., str]) -> None:
        self._handlers[name] = handler
        self._schemas.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": parameters,
                },
            }
        )

    def schemas(self) -> list[dict[str, Any]]:
        return list(self._schemas)

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        handler = self._handlers.get(name)
        if handler is None:
            return f"неизвестный инструмент: {name}"
        try:
            return str(handler(**arguments))
        except TypeError as exc:
            return f"ошибка инструмента {name}: {exc}"


def default_tools() -> ToolRegistry:
    """Тестовые echo и get_time. На каждом ходе уходят модели, она может их вызвать."""
    registry = ToolRegistry()
    registry.register(
        "echo",
        "Возвращает переданный текст без изменений. Тестовый инструмент.",
        {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "Текст, который нужно вернуть"}},
            "required": ["text"],
        },
        echo,
    )
    registry.register(
        "get_time",
        "Возвращает текущее время в UTC. Тестовый инструмент.",
        {"type": "object", "properties": {}},
        get_time,
    )
    return registry

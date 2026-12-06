import json
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

from demo_orchestra.log_manager import logger


class LlmError(Exception):
    """Ни одна нода не ответила."""


@dataclass
class LlmDelta:
    text: str


@dataclass
class LlmToolCall:
    call_id: str
    name: str
    arguments: str


def pick_backends(urls: list[str], thread_id: str) -> list[str]:
    """Один и тот же тред начинает с одной и той же ноды. Остальные — запас."""
    if not urls:
        return []
    start = sum(thread_id.encode()) % len(urls)
    return urls[start:] + urls[:start]


async def events_from_payloads(payloads: AsyncIterator[dict[str, object]]) -> AsyncIterator[LlmDelta | LlmToolCall]:
    """Собирает куски OpenAI-стрима в текст и целые вызовы инструментов."""
    pending: dict[int, dict[str, str]] = {}
    async for payload in payloads:
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        choice = choices[0]
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if isinstance(delta, dict):
            text = delta.get("content")
            if isinstance(text, str) and text:
                yield LlmDelta(text)
            calls = delta.get("tool_calls")
            if isinstance(calls, list):
                for call in calls:
                    if not isinstance(call, dict):
                        continue
                    index = call.get("index")
                    slot = index if isinstance(index, int) else 0
                    item = pending.setdefault(slot, {"id": "", "name": "", "arguments": ""})
                    call_id = call.get("id")
                    if isinstance(call_id, str):
                        item["id"] = call_id
                    function = call.get("function")
                    if isinstance(function, dict):
                        name = function.get("name")
                        arguments = function.get("arguments")
                        if isinstance(name, str):
                            item["name"] += name
                        if isinstance(arguments, str):
                            item["arguments"] += arguments
        if choice.get("finish_reason") == "tool_calls":
            for item in pending.values():
                yield LlmToolCall(item["id"] or item["name"], item["name"], item["arguments"])
            pending.clear()
    for item in pending.values():
        if item["name"]:
            yield LlmToolCall(item["id"] or item["name"], item["name"], item["arguments"])


class HttpLlm:
    """Клиент OpenAI-совместимого vLLM. Поле model — псевдоним ноды, не имя весов."""

    def __init__(self, urls: list[str], api_key: str, model: str) -> None:
        self._urls = urls
        self._api_key = api_key
        self._model = model

    async def stream(
        self,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]],
        thread_id: str,
    ) -> AsyncIterator[LlmDelta | LlmToolCall]:
        urls = pick_backends(self._urls, thread_id)
        if not urls:
            raise LlmError("нет адресов модели")
        payload: dict[str, object] = {
            "model": self._model,
            "messages": messages,
            "stream": True,
            "temperature": 0.6,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        last_error = "модель недоступна"
        for url in urls:
            try:
                async for event in self._read(url, payload):
                    yield event
                return
            except (httpx.HTTPError, LlmError) as exc:
                last_error = str(exc) or last_error
                logger.warning("Нода %s не ответила: %s", url, last_error)
        raise LlmError(last_error)

    async def _read(self, url: str, payload: dict[str, object]) -> AsyncIterator[LlmDelta | LlmToolCall]:
        timeout = httpx.Timeout(120.0, connect=5.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST",
                f"{url}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key}"},
            ) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", errors="replace")
                    raise LlmError(f"{response.status_code} {body[:300]}")
                async for event in events_from_payloads(_payloads(response)):
                    yield event


async def _payloads(response: httpx.Response) -> AsyncIterator[dict[str, object]]:
    async for line in response.aiter_lines():
        if not line.startswith("data:"):
            continue
        data = line.removeprefix("data:").strip()
        if not data or data == "[DONE]":
            if data == "[DONE]":
                return
            continue
        parsed = json.loads(data)
        if isinstance(parsed, dict):
            yield parsed

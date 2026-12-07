"""Эмбеддинги multilingual-e5-small. Модель крутится на CPU ноды с видеокартой, не здесь."""

import httpx
from langchain_core.embeddings import Embeddings


class EmbedError(Exception):
    """Сервис эмбеддингов не ответил."""


class RemoteE5Embeddings(Embeddings):
    """Клиент LangChain к HTTP-сервису FastEmbed.

    e5 требует разные префиксы: passage для фрагмента документа, query для вопроса.
    Сервис получает уже готовую строку и сам префикс не добавляет.
    """

    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._embed([f"passage: {text}" for text in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([f"query: {text}"])[0]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if not self._base_url:
            raise EmbedError("адрес эмбеддингов не задан")
        try:
            response = httpx.post(
                f"{self._base_url}/embeddings",
                json={"input": texts, "model": self._model},
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=120.0,
            )
        except httpx.HTTPError as exc:
            raise EmbedError("эмбеддинги недоступны") from exc
        if response.status_code >= 400:
            raise EmbedError("эмбеддинги недоступны")
        payload = response.json()
        rows = payload.get("data")
        if not isinstance(rows, list):
            raise EmbedError("эмбеддинги вернули не список")
        rows.sort(key=lambda item: item.get("index", 0))
        return [row["embedding"] for row in rows]

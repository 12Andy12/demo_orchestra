import re
from dataclasses import dataclass

from demo_orchestra.constants import CHUNK_SIZE, RETRIEVAL_LIMIT

# Заметка видна любому поиску, пока нет своей базы. Её находит search_notes.
DEMO_NOTE = (
    "Демонстрационная заметка оркестратора: тестовый инструмент называется echo "
    "и возвращает переданный текст."
)


@dataclass(frozen=True)
class Chunk:
    user_id: str
    document_id: str
    text: str


def chunk_text(text: str, size: int = CHUNK_SIZE) -> list[str]:
    """Режет документ на куски фиксированной длины. Позже здесь будет нарезка по абзацам."""
    body = text.strip()
    if not body:
        return []
    return [body[start : start + size] for start in range(0, len(body), size)]


def _tokens(text: str) -> set[str]:
    return {word for word in re.findall(r"\w+", text.lower()) if len(word) > 2}


def search_notes(query: str, chunks: list[Chunk], limit: int = RETRIEVAL_LIMIT) -> list[Chunk]:
    """Тестовый поиск: оставляет фрагменты, в которых есть слова из вопроса."""
    query_tokens = _tokens(query)
    if not query_tokens:
        return []
    scored: list[tuple[int, Chunk]] = []
    for chunk in chunks:
        overlap = query_tokens & _tokens(chunk.text)
        if overlap:
            scored.append((len(overlap), chunk))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [chunk for _, chunk in scored[:limit]]


class Knowledge:
    """Память фрагментов в процессе. Позже те же методы напишет хранилище с векторами.

    Поиск на каждом ходе уже вызывается. Добавление фрагментов — нет:
    его зовёт только подписчик очереди, а сайт в эту очередь ничего не шлёт.
    Пока в памяти одна демонстрационная заметка.
    """

    def __init__(self) -> None:
        self._chunks: list[Chunk] = [
            Chunk(user_id="", document_id="demo", text=DEMO_NOTE),
        ]

    def add(self, user_id: str, document_id: str, parts: list[str]) -> int:
        """Кладёт фрагменты документа. С сайта пока не вызывается."""
        fresh = [
            Chunk(user_id=user_id, document_id=document_id, text=part)
            for part in parts
            if part.strip()
        ]
        self._chunks.extend(fresh)
        return len(fresh)

    def search(self, user_id: str, query: str, limit: int = RETRIEVAL_LIMIT) -> list[Chunk]:
        visible = [chunk for chunk in self._chunks if chunk.user_id in {"", user_id}]
        return search_notes(query, visible, limit)

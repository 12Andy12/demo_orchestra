"""Фрагменты документов пользователя и их векторы.

Поиск считает косинус только по строкам этого пользователя. На личных pdf этого
достаточно и не требует расширения pgvector на маленьком Postgres.
"""

import math
import uuid
from typing import NamedTuple, Protocol

import psycopg
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from psycopg.types.json import Jsonb

from demo_orchestra.constants import RETRIEVAL_LIMIT
from demo_orchestra.embeddings import EmbedError


class AddedChunks(NamedTuple):
    chunks: int
    replaced: tuple[str, ...]


class ListedDocument(NamedTuple):
    document_id: str
    filename: str
    chunks: int


class ChunkStore(Protocol):
    def add(self, user_id: str, document_id: str, filename: str, parts: list[str]) -> AddedChunks:
        """Кладёт фрагменты. Повтор того же файла у этого пользователя затирает прежнюю копию."""
        ...

    def list_documents(self, user_id: str) -> list[ListedDocument]:
        """Файлы пользователя: один пункт на документ, не на каждый фрагмент."""
        ...

    def delete(self, user_id: str, document_id: str) -> bool:
        """Удаляет фрагменты документа. Чужой id не трогает и возвращает False."""
        ...

    def filename_of(self, user_id: str, document_id: str) -> str | None:
        """Имя файла этого пользователя. Чужой документ выглядит как отсутствующий."""
        ...

    def search(self, user_id: str, query: str, limit: int = RETRIEVAL_LIMIT) -> list[Document]: ...


class ThreadDirectory(Protocol):
    def open(self, user_id: str, thread_id: str | None) -> str: ...


def _cosine(left: list[float], right: list[float]) -> float:
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right, strict=False):
        dot += a * b
        left_norm += a * a
        right_norm += b * b
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / math.sqrt(left_norm * right_norm)


class MemoryChunkStore:
    """Память процесса. Ею пользуются тесты. После перезапуска фрагменты пропадают."""

    def __init__(self, embeddings: Embeddings) -> None:
        self._embeddings = embeddings
        self._rows: list[dict[str, object]] = []

    def add(self, user_id: str, document_id: str, filename: str, parts: list[str]) -> AddedChunks:
        clean = [part for part in parts if part.strip()]
        if not clean:
            return AddedChunks(0, ())
        vectors = self._embeddings.embed_documents(clean)
        replaced = tuple(
            dict.fromkeys(
                str(row["document_id"])
                for row in self._rows
                if row["user_id"] == user_id and row["filename"] == filename
            )
        )
        self._rows = [
            row for row in self._rows if not (row["user_id"] == user_id and row["filename"] == filename)
        ]
        for text, vector in zip(clean, vectors, strict=True):
            self._rows.append(
                {
                    "user_id": user_id,
                    "document_id": document_id,
                    "filename": filename,
                    "content": text,
                    "embedding": vector,
                }
            )
        return AddedChunks(len(clean), replaced)

    def list_documents(self, user_id: str) -> list[ListedDocument]:
        counts: dict[tuple[str, str], int] = {}
        for row in self._rows:
            if row["user_id"] != user_id:
                continue
            key = (str(row["document_id"]), str(row["filename"]))
            counts[key] = counts.get(key, 0) + 1
        items = [ListedDocument(document_id, filename, chunks) for (document_id, filename), chunks in counts.items()]
        items.sort(key=lambda item: (item.filename, item.document_id))
        return items

    def delete(self, user_id: str, document_id: str) -> bool:
        kept = [
            row
            for row in self._rows
            if not (row["user_id"] == user_id and row["document_id"] == document_id)
        ]
        removed = len(kept) != len(self._rows)
        self._rows = kept
        return removed

    def filename_of(self, user_id: str, document_id: str) -> str | None:
        for row in self._rows:
            if row["user_id"] == user_id and row["document_id"] == document_id:
                return str(row["filename"])
        return None

    def search(self, user_id: str, query: str, limit: int = RETRIEVAL_LIMIT) -> list[Document]:
        if not query.strip() or not self._rows:
            return []
        try:
            query_vector = self._embeddings.embed_query(query)
        except EmbedError:
            return []
        scored: list[tuple[float, dict[str, object]]] = []
        for row in self._rows:
            if row["user_id"] != user_id:
                continue
            vector = row["embedding"]
            if not isinstance(vector, list):
                continue
            score = _cosine(query_vector, vector)
            if score > 0:
                scored.append((score, row))
        scored.sort(key=lambda item: item[0], reverse=True)
        return _diverse([_document(row) for _, row in scored], limit)


class MemoryThreads:
    def __init__(self) -> None:
        self._owners: dict[str, str] = {}

    def open(self, user_id: str, thread_id: str | None) -> str:
        if thread_id is None:
            new_id = str(uuid.uuid4())
            self._owners[new_id] = user_id
            return new_id
        owner = self._owners.get(thread_id)
        if owner != user_id:
            raise KeyError(thread_id)
        return thread_id


class PostgresChunkStore:
    def __init__(self, database_url: str, embeddings: Embeddings) -> None:
        self._url = database_url
        self._embeddings = embeddings

    def setup(self) -> None:
        with psycopg.connect(self._url, autocommit=True) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS orchestra_chunk (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding JSONB NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS orchestra_chunk_user_idx ON orchestra_chunk (user_id)"
            )

    def add(self, user_id: str, document_id: str, filename: str, parts: list[str]) -> AddedChunks:
        clean = [part for part in parts if part.strip()]
        if not clean:
            return AddedChunks(0, ())
        vectors = self._embeddings.embed_documents(clean)
        with psycopg.connect(self._url) as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    DELETE FROM orchestra_chunk
                    WHERE user_id = %s AND filename = %s
                    RETURNING document_id
                    """,
                    (user_id, filename),
                )
                replaced = tuple(dict.fromkeys(str(row[0]) for row in cursor.fetchall()))
                for text, vector in zip(clean, vectors, strict=True):
                    cursor.execute(
                        """
                        INSERT INTO orchestra_chunk (id, user_id, document_id, filename, content, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (str(uuid.uuid4()), user_id, document_id, filename, text, Jsonb(vector)),
                    )
        return AddedChunks(len(clean), replaced)

    def list_documents(self, user_id: str) -> list[ListedDocument]:
        with psycopg.connect(self._url) as conn:
            rows = conn.execute(
                """
                SELECT document_id, filename, COUNT(*)
                FROM orchestra_chunk
                WHERE user_id = %s
                GROUP BY document_id, filename
                ORDER BY filename, document_id
                """,
                (user_id,),
            ).fetchall()
        return [ListedDocument(str(row[0]), str(row[1]), int(row[2])) for row in rows]

    def delete(self, user_id: str, document_id: str) -> bool:
        with psycopg.connect(self._url, autocommit=True) as conn:
            cursor = conn.execute(
                """
                DELETE FROM orchestra_chunk
                WHERE user_id = %s AND document_id = %s
                """,
                (user_id, document_id),
            )
            return cursor.rowcount > 0

    def filename_of(self, user_id: str, document_id: str) -> str | None:
        with psycopg.connect(self._url) as conn:
            row = conn.execute(
                """
                SELECT filename
                FROM orchestra_chunk
                WHERE user_id = %s AND document_id = %s
                LIMIT 1
                """,
                (user_id, document_id),
            ).fetchone()
        if row is None:
            return None
        return str(row[0])

    def search(self, user_id: str, query: str, limit: int = RETRIEVAL_LIMIT) -> list[Document]:
        if not query.strip():
            return []
        try:
            query_vector = self._embeddings.embed_query(query)
        except EmbedError:
            return []
        with psycopg.connect(self._url) as conn:
            rows = conn.execute(
                """
                SELECT document_id, filename, content, embedding
                FROM orchestra_chunk
                WHERE user_id = %s
                """,
                (user_id,),
            ).fetchall()
        scored: list[tuple[float, tuple[object, ...]]] = []
        for row in rows:
            vector = row[3]
            if not isinstance(vector, list):
                continue
            score = _cosine(query_vector, vector)
            if score > 0:
                scored.append((score, row))
        scored.sort(key=lambda item: item[0], reverse=True)
        documents = [
            Document(
                page_content=str(row[2]),
                metadata={"document_id": str(row[0]), "filename": str(row[1])},
            )
            for _, row in scored
        ]
        return _diverse(documents, limit)


class PostgresThreads:
    def __init__(self, database_url: str) -> None:
        self._url = database_url

    def setup(self) -> None:
        with psycopg.connect(self._url, autocommit=True) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS orchestra_thread (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL
                )
                """
            )

    def open(self, user_id: str, thread_id: str | None) -> str:
        with psycopg.connect(self._url, autocommit=True) as conn:
            if thread_id is None:
                new_id = str(uuid.uuid4())
                conn.execute(
                    "INSERT INTO orchestra_thread (id, user_id) VALUES (%s, %s)",
                    (new_id, user_id),
                )
                return new_id
            owner = conn.execute(
                "SELECT user_id FROM orchestra_thread WHERE id = %s",
                (thread_id,),
            ).fetchone()
        if owner is None or owner[0] != user_id:
            raise KeyError(thread_id)
        return thread_id


def _diverse(documents: list[Document], limit: int) -> list[Document]:
    """Не отдаёт второй фрагмент, если он повторяет уже выбранный почти дословно."""
    chosen: list[Document] = []
    for document in documents:
        if any(_same_passage(document.page_content, item.page_content) for item in chosen):
            continue
        chosen.append(document)
        if len(chosen) == limit:
            break
    return chosen


def _same_passage(left: str, right: str) -> bool:
    first = " ".join(left.split())
    second = " ".join(right.split())
    if first == second:
        return True
    head = min(80, len(first), len(second))
    return head >= 40 and first[:head] == second[:head]


def _document(row: dict[str, object]) -> Document:
    return Document(
        page_content=str(row["content"]),
        metadata={"document_id": str(row["document_id"]), "filename": str(row["filename"])},
    )

"""Текст PDF и нарезка фрагментов. Векторы считает отдельный сервис на CPU."""

from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from demo_orchestra.constants import CHUNK_SIZE

# Личный документ, не книга. Дальше режем, чтобы не упереться в окно модели и в память.
MAX_PDF_PAGES = 50
MAX_PDF_CHARS = 200_000
MAX_CHUNKS = 200


class PdfTextError(Exception):
    """Файл не читается или в нём нет текстового слоя."""


def pdf_text(data: bytes) -> str:
    """Достаёт текст из PDF. Скан без слоя сюда не попадает: OCR нет."""
    try:
        reader = PdfReader(BytesIO(data))
    except PdfReadError as exc:
        raise PdfTextError("файл не читается как pdf") from exc
    pages: list[str] = []
    for page in reader.pages[:MAX_PDF_PAGES]:
        pages.append(page.extract_text() or "")
    text = "\n".join(pages).strip()
    if not text:
        raise PdfTextError("в pdf нет текстового слоя")
    return text[:MAX_PDF_CHARS]


def chunk_text(text: str, size: int = CHUNK_SIZE) -> list[str]:
    """Режет документ на куски около `size` символов, по границе слова.

    500 символов укладываются в окно multilingual-e5-small (512 токенов).
    Пробелы PDF схлопываются, чтобы колонки резюме не превращались в рваные обрывки.
    """
    body = " ".join(text.split())
    if not body:
        return []
    parts: list[str] = []
    start = 0
    while start < len(body) and len(parts) < MAX_CHUNKS:
        end = min(start + size, len(body))
        next_start = end
        if end < len(body):
            split = body.rfind(" ", start, end)
            if split > start:
                end = split
                next_start = split + 1
        piece = body[start:end].strip()
        if piece:
            parts.append(piece)
        start = next_start
    return parts

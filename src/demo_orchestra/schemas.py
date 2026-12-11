from pydantic import BaseModel, Field


class TurnRequest(BaseModel):
    thread_id: str | None = None
    text: str = Field(min_length=1, max_length=8000)
    model: str | None = Field(default=None, max_length=128)


class ModelItem(BaseModel):
    id: str
    label: str


class ModelListResponse(BaseModel):
    default: str
    models: list[ModelItem]


class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    chunks: int


class DocumentItem(BaseModel):
    document_id: str
    filename: str
    chunks: int


class DocumentListResponse(BaseModel):
    documents: list[DocumentItem]


class IndexMessage(BaseModel):
    """Тело очереди orchestra.index. Сайт шлёт pdf на /v1/documents, не сюда."""

    user_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class StoredMessage(BaseModel):
    role: str
    content: str


class ThreadView(BaseModel):
    id: str
    messages: list[StoredMessage]

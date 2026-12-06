from pydantic import BaseModel, Field


class TurnRequest(BaseModel):
    thread_id: str | None = None
    text: str = Field(min_length=1, max_length=8000)


class IndexMessage(BaseModel):
    """Тело очереди orchestra.index. С сайта пока не отправляется, пишет только тест."""

    user_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class StoredMessage(BaseModel):
    role: str
    content: str


class ThreadView(BaseModel):
    id: str
    messages: list[StoredMessage]

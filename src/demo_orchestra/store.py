import uuid
from dataclasses import dataclass, field

from demo_orchestra.constants import HISTORY_LIMIT
from demo_orchestra.schemas import StoredMessage, ThreadView


@dataclass
class Thread:
    id: str
    user_id: str
    messages: list[StoredMessage] = field(default_factory=list)


class MemoryStore:
    """Диалоги в памяти процесса. После перезапуска пропадают, в браузере остаётся только id треда."""

    def __init__(self) -> None:
        self._threads: dict[str, Thread] = {}

    def open(self, user_id: str, thread_id: str | None) -> Thread:
        if thread_id:
            thread = self._threads.get(thread_id)
            if thread is None or thread.user_id != user_id:
                raise KeyError(thread_id)
            return thread
        thread = Thread(id=str(uuid.uuid4()), user_id=user_id)
        self._threads[thread.id] = thread
        return thread

    def add(self, thread: Thread, role: str, content: str) -> None:
        thread.messages.append(StoredMessage(role=role, content=content))

    def history(self, thread: Thread, limit: int = HISTORY_LIMIT) -> list[StoredMessage]:
        return thread.messages[-limit:]

    def view(self, user_id: str, thread_id: str) -> ThreadView:
        thread = self.open(user_id, thread_id)
        return ThreadView(id=thread.id, messages=list(thread.messages))

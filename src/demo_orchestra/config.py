from dataclasses import dataclass
from functools import lru_cache
from typing import Self

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass(frozen=True)
class ModelOption:
    id: str
    label: str


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    RABBITMQ_URL: str = "amqp://guest:guest@localhost:5672/"
    SERVICE_TOKEN: SecretStr
    # Один OpenAI-совместимый адрес LiteLLM. Запасные ноды задаются в конфиге прокси.
    LLM_BASE_URL: str = "http://127.0.0.1:4000/v1"
    LLM_API_KEY: SecretStr
    LLM_MODEL: str = "qwen"
    # id или id|подпись через запятую. Имена совпадают с model_name прокси.
    LLM_MODELS: str = (
        "qwen|Qwen,"
        "openai/gpt-5-mini|ChatGPT,"
        "deepseek/deepseek-v4.1-flash|DeepSeek,"
        "google/gemini-4-hydrogen|Gemini"
    )
    # Postgres API. Треды LangGraph и фрагменты pdf живут здесь. Весов модели тут нет.
    DATABASE_URL: str = ""
    # FastEmbed на компьютере с видеокартой. Пусто — поиск и загрузка pdf отвечают ошибкой, чат жив.
    EMBED_URL: str = ""
    EMBED_API_KEY: SecretStr = SecretStr("")
    EMBED_MODEL: str = "intfloat/multilingual-e5-small"
    DATA_DIR: str = "data/pdfs"
    HOST: str = "0.0.0.0"
    PORT: int = 8090

    @field_validator("SERVICE_TOKEN", "LLM_API_KEY")
    @classmethod
    def reject_placeholder(cls, value: SecretStr) -> SecretStr:
        secret = value.get_secret_value().strip()
        if not secret or secret == "change-me":
            raise ValueError("секрет не задан")
        return SecretStr(secret)

    @field_validator("EMBED_API_KEY")
    @classmethod
    def reject_embed_placeholder(cls, value: SecretStr) -> SecretStr:
        secret = value.get_secret_value().strip()
        if secret == "change-me":
            raise ValueError("секрет не задан")
        return SecretStr(secret)

    @field_validator("LLM_BASE_URL")
    @classmethod
    def normalize_base_url(cls, value: str) -> str:
        url = value.strip().rstrip("/")
        if not url:
            raise ValueError("адрес модели не задан")
        return url

    @field_validator("LLM_MODEL")
    @classmethod
    def normalize_model(cls, value: str) -> str:
        name = value.strip()
        if not name:
            raise ValueError("модель по умолчанию не задана")
        return name

    @model_validator(mode="after")
    def default_model_is_listed(self) -> Self:
        if self.LLM_MODEL not in {item.id for item in self.models()}:
            raise ValueError("модель по умолчанию не в списке")
        return self

    def models(self) -> list[ModelOption]:
        """Список, который видит сайт. Прокси в этот момент не опрашивается."""
        options: list[ModelOption] = []
        seen: set[str] = set()
        for raw in self.LLM_MODELS.split(","):
            piece = raw.strip()
            if not piece:
                continue
            ident, separator, label = piece.partition("|")
            model_id = ident.strip()
            if not model_id or model_id in seen:
                continue
            seen.add(model_id)
            shown = label.strip() if separator else ""
            options.append(ModelOption(id=model_id, label=shown or model_id))
        return options

    def resolve_model(self, name: str | None) -> str:
        """Пустое имя — модель по умолчанию. Чужое имя — ошибка до стрима."""
        chosen = (name or "").strip() or self.LLM_MODEL
        if chosen not in {item.id for item in self.models()}:
            raise ValueError("неизвестная модель")
        return chosen

    def embed_api_key(self) -> str:
        own = self.EMBED_API_KEY.get_secret_value().strip()
        return own or self.LLM_API_KEY.get_secret_value()


@lru_cache
def get_settings() -> Settings:
    return Settings()

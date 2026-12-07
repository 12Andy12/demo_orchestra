from functools import lru_cache

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    RABBITMQ_URL: str = "amqp://guest:guest@localhost:5672/"
    SERVICE_TOKEN: SecretStr
    LLM_BACKENDS: str = "http://127.0.0.1:8010/v1"
    LLM_API_KEY: SecretStr
    LLM_MODEL: str = "qwen"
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

    def backend_urls(self) -> list[str]:
        """Адреса нод vLLM. Несколько штук — запасные, имя модели на всех одно."""
        return [item.strip().rstrip("/") for item in self.LLM_BACKENDS.split(",") if item.strip()]

    def embed_api_key(self) -> str:
        own = self.EMBED_API_KEY.get_secret_value().strip()
        return own or self.LLM_API_KEY.get_secret_value()


@lru_cache
def get_settings() -> Settings:
    return Settings()

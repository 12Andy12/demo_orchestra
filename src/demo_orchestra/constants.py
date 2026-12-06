# Очередь индексации документов. Слушатель есть, API сайта сюда пока ничего не публикует.
INDEX_QUEUE = "orchestra.index"
INDEX_DLQ = f"{INDEX_QUEUE}.dlq"
INDEX_DLX = "orchestra.index.dlx"
DELIVERY_LIMIT = 3
DEAD_LETTER_STRATEGY = "at-least-once"

SERVICE_TOKEN_HEADER = "X-Service-Token"
USER_ID_HEADER = "X-User-Id"

HISTORY_LIMIT = 12
MAX_TOOL_STEPS = 3
CHUNK_SIZE = 500
RETRIEVAL_LIMIT = 3

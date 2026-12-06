import logging

logger = logging.getLogger("demo_orchestra")
_configured = False


def setup_logging(level: int = logging.INFO) -> None:
    global _configured
    if _configured:
        return
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for name in ("aio_pika", "aiormq", "pamqp", "httpx"):
        logging.getLogger(name).setLevel(logging.WARNING)
    _configured = True

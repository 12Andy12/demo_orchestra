import uvicorn

from demo_orchestra.app import create_app
from demo_orchestra.config import get_settings
from demo_orchestra.log_manager import setup_logging

setup_logging()
app = create_app(get_settings())


def main() -> None:
    setup_logging()
    settings = get_settings()
    uvicorn.run(
        "demo_orchestra.__main__:app",
        host=settings.HOST,
        port=settings.PORT,
        factory=False,
    )


if __name__ == "__main__":
    main()

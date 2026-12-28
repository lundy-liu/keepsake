"""Entry point for the Keepsake ReAct SSE API."""

import uvicorn
from fastapi import FastAPI

from app.api.v1.react_router import create_app
from app.core.llm import create_llm
from app.core.version_controller import VersionedReActRunner, default_controller


def build_app() -> FastAPI:
    application = create_app()
    application.state.runner = VersionedReActRunner(default_controller, create_llm())
    return application


app = build_app()


def main() -> None:
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()

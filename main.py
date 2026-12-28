"""Entry point for the Keepsake ReAct SSE API."""

import uvicorn

from app.api.v1.react_router import create_app


def main() -> None:
    uvicorn.run(create_app(), host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()

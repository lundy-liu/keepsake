"""Minimal ReAct SSE API following OpenAI Responses API streaming conventions.

POST /api/react accepts a user message and emits semantic server-sent events:
    event: <type>
    data:  {"type": "<type>", "sequence_number": <int>, ...}

Lifecycle events are emitted by the SSE adapter:
    response.created | response.output_text.done | response.completed | response.failed | error
Content events are yielded by the ReActRunner:
    response.reasoning_text.delta   # Thought:     {"delta": "..."}
    response.output_item.added      # Action:      {"item": {"type": "function_call", ...}}
    response.react.observation      # Observation: {"output": "...", "ok": bool, "data"?: ..., "error"?: ...}
    response.output_text.delta      # Answer:      {"delta": "..."}
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, FastAPI, Request
from pydantic import BaseModel

from app.contracts import ChatContext, ReActRunner
from app.infra.sse import SSEResponse, react_sse_response

router = APIRouter(prefix="/api", tags=["react"])


class ReActRouterRequestBody(BaseModel):
    """The body of POST /api/react."""

    message: str


class ReActRouterRequestHeader(BaseModel):
    """The header of POST /api/react."""

    token: str
    message_id: str
    session_id: str
    version: str


def get_request_header(request: Request) -> ReActRouterRequestHeader:
    """Parse the declared header fields from HTTP request headers."""
    return ReActRouterRequestHeader(
        token=request.headers.get("token", ""),
        message_id=request.headers.get("message_id", ""),
        session_id=request.headers.get("session_id", ""),
        version=request.headers.get("version", ""),
    )


def get_runner(request: Request) -> ReActRunner:
    """Return the ReActRunner registered on app.state at startup."""
    runner = getattr(request.app.state, "runner", None)
    if runner is None:
        raise RuntimeError("No ReActRunner configured; set app.state.runner at startup")
    return runner


@router.post("/react", response_class=SSEResponse)
async def react_stream(
    body: ReActRouterRequestBody,
    request: Request,
    header: ReActRouterRequestHeader = Depends(get_request_header),
) -> SSEResponse:
    """Stream the ReActRunner's response to the user message."""
    runner = get_runner(request)
    ctx = ChatContext(
        message=body.message,
        message_id=header.message_id,
        session_id=header.session_id,
        version=header.version,
    )
    return react_sse_response(runner, ctx, request.is_disconnected)


def create_app() -> FastAPI:
    application = FastAPI(title="Keepsake ReAct API")
    application.include_router(router)
    return application


app = create_app()

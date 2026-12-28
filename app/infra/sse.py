"""SSE transport helpers following OpenAI Responses API streaming conventions.

Framing (generic): SSEEmitter, SSEResponse
ReAct adapter: stream_react_events, react_sse_response
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any
from uuid import uuid4

from fastapi.responses import StreamingResponse

from app.contracts import ChatContext, ReActRunner
from app.infra.logger import log_context

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}

DisconnectCheck = Callable[[], Awaitable[bool]]


# --- Framing ----------------------------------------------------------------


class SSEEmitter:
    """Assigns monotonic sequence numbers and formats semantic SSE frames."""

    def __init__(self) -> None:
        self.sequence_number = 0

    def emit(self, event: str, data: dict[str, Any] | None = None) -> str:
        payload = {"type": event, "sequence_number": self.sequence_number, **(data or {})}
        self.sequence_number += 1
        return f"event: {event}\ndata: {json.dumps(payload, allow_nan=False, ensure_ascii=False)}\n\n"


class SSEResponse(StreamingResponse):
    """StreamingResponse preconfigured with SSE media type and anti-buffering headers."""

    media_type = "text/event-stream"

    def __init__(self, content: AsyncIterator[str]) -> None:
        super().__init__(content, headers=SSE_HEADERS)


# --- ReAct adapter -----------------------------------------------------------


async def stream_react_events(
    runner: ReActRunner,
    ctx: ChatContext,
    is_disconnected: DisconnectCheck,
) -> AsyncIterator[str]:
    """Emit lifecycle events and forward the runner's semantic content events."""
    emitter = SSEEmitter()
    response_meta = {
        "id": f"resp_{uuid4().hex}",
        "object": "response",
        "created_at": int(time.time()),
        "status": "in_progress",
        "model": "keepsake-react",
        "output": [],
        "usage": None,
    }
    answer_parts: list[str] = []

    with log_context(session_id=ctx.session_id, message_id=ctx.message_id):
        yield emitter.emit("response.created", {"response": dict(response_meta)})
        try:
            async for item in runner.stream(ctx):
                if await is_disconnected():
                    return
                if item.event == "response.output_text.delta":
                    answer_parts.append(item.data.get("delta", ""))
                yield emitter.emit(item.event, item.data)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # Report mid-stream failures instead of silently closing the stream
            yield emitter.emit("error", {"message": str(exc)})
            yield emitter.emit("response.failed", {"response": {**response_meta, "status": "failed"}})
            return

        text = "".join(answer_parts)
        item_id = f"msg_{uuid4().hex}"
        yield emitter.emit(
            "response.output_text.done",
            {"item_id": item_id, "output_index": 0, "content_index": 0, "text": text},
        )
        output = [
            {
                "id": item_id,
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text}],
            }
        ]
        yield emitter.emit("response.completed", {"response": {**response_meta, "status": "completed", "output": output}})


def react_sse_response(
    runner: ReActRunner,
    ctx: ChatContext,
    is_disconnected: DisconnectCheck,
) -> SSEResponse:
    """Build an SSE response that streams a ReActRunner's events."""
    return SSEResponse(stream_react_events(runner, ctx, is_disconnected))

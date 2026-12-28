"""Async HTTP client wrapper with a shared connection pool.

Methods return `httpx.Response`; call `raise_for_status()` on the response when
HTTP errors should be treated as exceptions.
"""

from __future__ import annotations

from types import TracebackType
from typing import Any

import httpx

from app.infra.logger import get_logger

DEFAULT_TIMEOUT = 30.0
SENSITIVE_HEADERS = frozenset({"authorization", "token", "x-api-key", "cookie"})
logger = get_logger(__name__)


def _mask_headers(headers: dict[str, str]) -> dict[str, str]:
    return {
        k: ("***" if k.lower() in SENSITIVE_HEADERS else v)
        for k, v in headers.items()
    }


class HTTPClient:
    """Thin async wrapper around httpx.AsyncClient for GET/POST/PATCH/DELETE."""

    def __init__(
        self,
        *,
        base_url: str = "",
        timeout: float = DEFAULT_TIMEOUT,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._client = httpx.AsyncClient(base_url=base_url, timeout=timeout, headers=headers)

    async def __aenter__(self) -> HTTPClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def request(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        json: Any = None,
        data: Any = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        request_headers = {**self._client.headers, **(headers or {})}
        body = json if json is not None else data
        logger.info(
            "%s %s | request headers=%s params=%s body=%s",
            method,
            url,
            _mask_headers(dict(request_headers)),
            params,
            body,
        )
        response = await self._client.request(
            method, url, params=params, json=json, data=data, headers=headers
        )
        logger.info(
            "%s %s | response status=%s headers=%s body=%s",
            method,
            url,
            response.status_code,
            dict(response.headers),
            response.text,
        )
        return response

    async def get(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        return await self.request("GET", url, params=params, headers=headers)

    async def post(
        self,
        url: str,
        *,
        json: Any = None,
        data: Any = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        return await self.request("POST", url, params=params, json=json, data=data, headers=headers)

    async def patch(
        self,
        url: str,
        *,
        json: Any = None,
        data: Any = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        return await self.request("PATCH", url, params=params, json=json, data=data, headers=headers)

    async def delete(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        return await self.request("DELETE", url, params=params, headers=headers)

"""Request metrics and optional Langfuse tracing."""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

from fastapi import Request, Response
from langfuse import Langfuse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from app.config import Settings, get_settings

REQUESTS = Counter("rag_http_requests_total", "HTTP requests", ["route", "method", "status"])
LATENCY = Histogram("rag_http_request_seconds", "HTTP request latency", ["route", "method"])
TOKENS = Counter("rag_llm_tokens_total", "LLM tokens", ["model", "direction"])
FAILURES = Counter("rag_query_failures_total", "Query failures", ["stage"])


@lru_cache
def _langfuse_client(public_key: str, secret_key: str, base_url: str, environment: str) -> Langfuse:
    return Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        base_url=base_url,
        environment=environment,
    )


def langfuse_client(settings: Settings | None = None) -> Langfuse | None:
    settings = settings or get_settings()
    public = settings.langfuse_public_key.get_secret_value() if settings.langfuse_public_key else ""
    secret = settings.langfuse_secret_key.get_secret_value() if settings.langfuse_secret_key else ""
    if not public or not secret:
        return None
    return _langfuse_client(public, secret, settings.langfuse_base_url, settings.app_env)


class NoopObservation:
    trace_id: str | None = None

    def update(self, **kwargs: Any) -> None:
        pass


@contextmanager
def observation(name: str, *, settings: Settings, **kwargs: Any) -> Iterator[Any]:
    client = langfuse_client(settings)
    if client is None:
        yield NoopObservation()
    else:
        with client.start_as_current_observation(name=name, **kwargs) as span:
            yield span


def metrics_response() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


async def metrics_middleware(request: Request, call_next: Any) -> Response:
    from time import perf_counter

    started = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        path = route.path if route is not None else "unmatched"
        if path != "/metrics":
            REQUESTS.labels(path, request.method, str(status)).inc()
            LATENCY.labels(path, request.method).observe(perf_counter() - started)

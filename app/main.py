"""FastAPI application entrypoint.

Run with::

    uvicorn app.main:app --reload --port 8001
"""

from __future__ import annotations

import json
import logging
import re
import sys
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

load_dotenv()  # AZURE_FOUNDRY_* and other settings from .env (read via os.getenv)

from app.agents.orchestrator import AgentOrchestrator  # noqa: E402
from app.routers import llm  # noqa: E402
from app.services.azure_foundry import AzureFoundryService  # noqa: E402

logger = logging.getLogger(__name__)

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9\-]{8,64}$")
CHATBOT_PATH = "/api/llm/chatbot/query"


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    cors_origins: str = "http://localhost:5173,http://localhost:3000"
    log_level: str = "INFO"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


class JsonLogFormatter(logging.Formatter):
    """One JSON object per line. Never log API keys or full prompts at INFO."""

    _STANDARD = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime"}

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in self._STANDARD:
                payload[key] = "[REDACTED]" if any(s in key.lower() for s in ("key", "secret", "token")) else value
        if record.exc_info:
            payload["exc_type"] = record.exc_info[0].__name__ if record.exc_info[0] else None
        return json.dumps(payload, default=str)


def configure_logging(level: str) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonLogFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())
    for noisy in ("httpx", "httpcore", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


class RequestIdMiddleware:
    """Assigns each request an id (reusing a well-formed X-Request-ID) and returns it as a header."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        incoming = dict(scope.get("headers", [])).get(b"x-request-id", b"").decode("latin-1")
        request_id = incoming if _REQUEST_ID_RE.match(incoming) else str(uuid.uuid4())
        scope.setdefault("state", {})["request_id"] = request_id

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
            await send(message)

        await self.app(scope, receive, send_with_id)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = AppSettings()
    configure_logging(settings.log_level)
    service = AzureFoundryService()
    # Fails fast on malformed agents.md / skills.md.
    orchestrator = AgentOrchestrator(service)
    app.state.llm_service = service
    app.state.orchestrator = orchestrator
    if not service.is_configured():
        logger.warning("azure_foundry_not_configured")
    logger.info("startup_complete", extra={"agents": list(orchestrator.agents), "model": service.model})
    try:
        yield
    finally:
        weather_agent = orchestrator.agents.get("weather_expert")
        tool = getattr(weather_agent, "tool", None)
        if tool is not None:
            tool.close()


def create_app() -> FastAPI:
    settings = AppSettings()
    app = FastAPI(
        title="Multi-Agent Chatbot",
        version="1.0.0",
        description="LangGraph orchestrator that routes each query to an enabled specialist agent.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
        expose_headers=["X-Request-ID"],
    )
    app.add_middleware(RequestIdMiddleware)

    @app.exception_handler(Exception)
    async def unhandled_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = str(getattr(request.state, "request_id", "") or uuid.uuid4())
        logger.exception("unhandled_exception", extra={"error_type": type(exc).__name__, "path": request.url.path})
        if request.url.path == CHATBOT_PATH:
            body = {
                "response": "Sorry, something went wrong while handling your request.",
                "agent": "none",
                "error": "Internal error",
                "tool_calls": [],
                "request_id": request_id,
                "routing_trace": {"selected_agent": "none", "tool_names": []},
            }
            return JSONResponse(status_code=200, content=body, headers={"X-Request-ID": request_id})
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error", "request_id": request_id},
            headers={"X-Request-ID": request_id},
        )

    # Platform probes (outside app/routers/llm.py; used by the Docker HEALTHCHECK and Azure probes).
    @app.get("/health", include_in_schema=False)
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready", include_in_schema=False)
    async def ready(request: Request) -> JSONResponse:
        service: AzureFoundryService | None = getattr(request.app.state, "llm_service", None)
        orchestrator: AgentOrchestrator | None = getattr(request.app.state, "orchestrator", None)
        checks = {
            "config": f"ok ({len(orchestrator.agents)} agents)" if orchestrator else "not loaded",
            "llm": "ok" if service and service.is_configured() else "AZURE_FOUNDRY_ENDPOINT / AZURE_FOUNDRY_API_KEY not set",
        }
        is_ready = all(v.startswith("ok") for v in checks.values())
        return JSONResponse(
            status_code=200 if is_ready else 503,
            content={"status": "ready" if is_ready else "not_ready", "checks": checks},
        )

    app.include_router(llm.router)
    return app


app = create_app()

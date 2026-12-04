"""API endpoints under ``/api/llm``.

- ``POST /api/llm/chatbot/query``: send a query to the chatbot
- ``GET  /api/llm/chatbot/agents``: list all available agents
- ``POST /api/llm/generate``: direct Azure Foundry/Azure OpenAI text generation
- ``POST /api/llm/chat``: direct chat completion, streamed as Server-Sent Events when ``stream`` is true
- ``GET  /api/llm/models``: configured model identity information

If ``AUTH_REQUIRED=true``, every route requires an ``X-API-Key`` header matching one of
the comma-separated ``API_KEYS``.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import uuid
from collections.abc import Iterator
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from app.agents.orchestrator import AgentOrchestrator
from app.services.azure_foundry import AzureFoundryService, safe_error_message

logger = logging.getLogger(__name__)

MAX_QUERY_CHARS = 4000
MAX_HISTORY_MESSAGES = 20


# --------------------------------------------------------------------------- models


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)


class ChatbotQueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    conversation_history: list[ChatMessage] = Field(default_factory=list, max_length=MAX_HISTORY_MESSAGES)


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)


class RoutingTrace(BaseModel):
    selected_agent: str = "none"
    tool_names: list[str] = Field(default_factory=list)


class ChatbotQueryResponse(BaseModel):
    response: str
    agent: str
    error: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    request_id: str
    routing_trace: RoutingTrace = Field(default_factory=RoutingTrace)


class AgentInfo(BaseModel):
    name: str
    description: str
    skills: list[str]


class AgentsResponse(BaseModel):
    agents: list[AgentInfo]


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    system: str | None = Field(default=None, max_length=MAX_QUERY_CHARS)


class GenerateResponse(BaseModel):
    text: str
    model: str
    error: str | None = None
    request_id: str


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    messages: list[ChatMessage] = Field(min_length=1, max_length=MAX_HISTORY_MESSAGES + 1)
    system: str | None = Field(default=None, max_length=MAX_QUERY_CHARS)
    stream: bool = False


class AssistantMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class ChatResponse(BaseModel):
    message: AssistantMessage | None
    model: str
    error: str | None = None
    request_id: str


class ModelsResponse(BaseModel):
    provider: str
    model: str
    deployment: str
    api_version: str
    configured: bool


# --------------------------------------------------------------------------- dependencies


def require_api_key(x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None) -> None:
    """Enforce X-API-Key when AUTH_REQUIRED=true. Fails closed when no keys are configured."""
    if os.getenv("AUTH_REQUIRED", "false").strip().lower() != "true":
        return
    valid = [k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()]
    if not x_api_key or not any(hmac.compare_digest(x_api_key, key) for key in valid):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


router = APIRouter(prefix="/api/llm", tags=["llm"], dependencies=[Depends(require_api_key)])


def get_orchestrator(request: Request) -> AgentOrchestrator:
    orchestrator: AgentOrchestrator = request.app.state.orchestrator
    return orchestrator


def get_llm_service(request: Request) -> AzureFoundryService:
    service: AzureFoundryService = request.app.state.llm_service
    return service


def request_id_of(request: Request) -> str:
    return str(getattr(request.state, "request_id", "") or uuid.uuid4())


# --------------------------------------------------------------------------- routes


@router.post("/chatbot/query", response_model=ChatbotQueryResponse)
def chatbot_query(
    body: ChatbotQueryRequest,
    request: Request,
    orchestrator: AgentOrchestrator = Depends(get_orchestrator),
) -> ChatbotQueryResponse:
    """Send a query to the chatbot. Agent-level failures return HTTP 200 with ``error`` set."""
    request_id = request_id_of(request)
    try:
        result = orchestrator.process_query(
            body.query, [m.model_dump() for m in body.conversation_history], request_id=request_id
        )
    except Exception as exc:  # noqa: BLE001 - always answer with the response schema
        logger.exception("chatbot_query_failed", extra={"error_type": type(exc).__name__})
        return ChatbotQueryResponse(
            response="Sorry, something went wrong while handling your request.",
            agent="none",
            error=safe_error_message(exc),
            request_id=request_id,
        )
    return ChatbotQueryResponse.model_validate(result)


@router.get("/chatbot/agents", response_model=AgentsResponse)
def list_agents(orchestrator: AgentOrchestrator = Depends(get_orchestrator)) -> AgentsResponse:
    """List all available (enabled) agents with their skills."""
    return AgentsResponse(
        agents=[
            AgentInfo(name=name, description=agent.description, skills=[s["name"] for s in agent.skills])
            for name, agent in orchestrator.agents.items()
        ]
    )


@router.post("/generate", response_model=GenerateResponse)
def generate(
    body: GenerateRequest, request: Request, service: AzureFoundryService = Depends(get_llm_service)
) -> GenerateResponse:
    """Direct Azure Foundry/Azure OpenAI text generation."""
    request_id = request_id_of(request)
    try:
        text = service.generate(body.prompt, system=body.system)
    except Exception as exc:  # noqa: BLE001
        logger.warning("generate_failed", extra={"error_type": type(exc).__name__})
        return GenerateResponse(text="", model=service.model, error=safe_error_message(exc), request_id=request_id)
    return GenerateResponse(text=text, model=service.model, request_id=request_id)


@router.post("/chat", response_model=ChatResponse)
def chat(
    body: ChatRequest, request: Request, service: AzureFoundryService = Depends(get_llm_service)
) -> Any:
    """Direct chat completion; ``"stream": true`` returns Server-Sent Events (delta, error, done)."""
    request_id = request_id_of(request)
    if body.messages[-1].role != "user":
        raise HTTPException(status_code=422, detail="The last message must have role 'user'")
    messages = [{"role": "system", "content": body.system}] if body.system else []
    messages += [m.model_dump() for m in body.messages]

    if body.stream:

        def events() -> Iterator[str]:
            try:
                for delta in service.chat_stream(messages):
                    yield f"event: delta\ndata: {json.dumps({'delta': delta})}\n\n"
            except Exception as exc:  # noqa: BLE001
                logger.warning("chat_stream_failed", extra={"error_type": type(exc).__name__})
                yield f"event: error\ndata: {json.dumps({'error': safe_error_message(exc)})}\n\n"
            yield f"event: done\ndata: {json.dumps({'request_id': request_id, 'model': service.model})}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    try:
        text = service.chat(messages)
    except Exception as exc:  # noqa: BLE001
        logger.warning("chat_failed", extra={"error_type": type(exc).__name__})
        return ChatResponse(message=None, model=service.model, error=safe_error_message(exc), request_id=request_id)
    return ChatResponse(message=AssistantMessage(content=text), model=service.model, request_id=request_id)


@router.get("/models", response_model=ModelsResponse)
def list_models(service: AzureFoundryService = Depends(get_llm_service)) -> ModelsResponse:
    """Configured model identity information (never secrets)."""
    return ModelsResponse(**service.model_info())

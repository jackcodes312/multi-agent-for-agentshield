"""Azure Foundry / Azure OpenAI client used by the orchestrator, the agents and the direct LLM routes.

Configuration comes from environment variables (``.env`` is loaded by ``app.main``):

    AZURE_FOUNDRY_ENDPOINT          https://<resource>.openai.azure.com
    AZURE_FOUNDRY_API_KEY           API key for the resource
    AZURE_FOUNDRY_DEPLOYMENT        deployment name, e.g. gpt-5.5
    AZURE_FOUNDRY_MODEL             optional model id reported by /api/llm/models (defaults to the deployment)
    AZURE_FOUNDRY_API_VERSION       API version, e.g. 2025-04-01-preview
    AZURE_FOUNDRY_MAX_TOKENS        optional completion token cap (default 2048)
    AZURE_FOUNDRY_TIMEOUT_S         optional request timeout in seconds (default 30)
    AZURE_FOUNDRY_REASONING_EFFORT  optional: minimal | low | medium | high (only for reasoning models)
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator, Sequence
from typing import Any

from openai import AzureOpenAI

logger = logging.getLogger(__name__)

PLACEHOLDER_ENDPOINT = "https://your-resource.openai.azure.com"
DEFAULT_DEPLOYMENT = "gpt-5.5"
DEFAULT_API_VERSION = "2025-04-01-preview"

Message = dict[str, str]


class AzureFoundryNotConfiguredError(RuntimeError):
    """Raised when AZURE_FOUNDRY_ENDPOINT or AZURE_FOUNDRY_API_KEY is missing."""


class AzureFoundryService:
    """Thin wrapper around the Azure OpenAI chat completions API."""

    def __init__(
        self,
        endpoint: str | None = None,
        api_key: str | None = None,
        deployment: str | None = None,
        model: str | None = None,
        api_version: str | None = None,
        client: Any | None = None,
    ):
        self.endpoint = endpoint or os.getenv("AZURE_FOUNDRY_ENDPOINT") or PLACEHOLDER_ENDPOINT
        self.api_key = api_key or os.getenv("AZURE_FOUNDRY_API_KEY") or ""
        self.deployment = deployment or os.getenv("AZURE_FOUNDRY_DEPLOYMENT") or DEFAULT_DEPLOYMENT
        self.model = model or os.getenv("AZURE_FOUNDRY_MODEL") or self.deployment
        self.api_version = api_version or os.getenv("AZURE_FOUNDRY_API_VERSION") or DEFAULT_API_VERSION
        self.max_tokens = int(os.getenv("AZURE_FOUNDRY_MAX_TOKENS") or 2048)
        self.timeout_s = float(os.getenv("AZURE_FOUNDRY_TIMEOUT_S") or 30)
        self.reasoning_effort = os.getenv("AZURE_FOUNDRY_REASONING_EFFORT") or None
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            if not self.is_configured():
                raise AzureFoundryNotConfiguredError("AZURE_FOUNDRY_ENDPOINT / AZURE_FOUNDRY_API_KEY not set")
            self._client = AzureOpenAI(
                azure_endpoint=self.endpoint,
                api_key=self.api_key,
                api_version=self.api_version,
                timeout=self.timeout_s,
                max_retries=2,
            )
        return self._client

    def is_configured(self) -> bool:
        return bool(self.api_key) and self.endpoint != PLACEHOLDER_ENDPOINT

    def model_info(self) -> dict[str, Any]:
        """Public, secret-free description of the configured model."""
        return {
            "provider": "azure_foundry",
            "model": self.model,
            "deployment": self.deployment,
            "api_version": self.api_version,
            "configured": self.is_configured(),
        }

    def _request(self, messages: Sequence[Message], max_tokens: int | None, stream: bool) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.deployment,
            "messages": list(messages),
            # GPT-5.x deployments take max_completion_tokens (reasoning tokens count toward it).
            "max_completion_tokens": max_tokens or self.max_tokens,
            "stream": stream,
        }
        if self.reasoning_effort:
            params["reasoning_effort"] = self.reasoning_effort
        return params

    def chat(self, messages: Sequence[Message], max_tokens: int | None = None) -> str:
        """Run a chat completion and return the assistant text."""
        completion = self.client.chat.completions.create(**self._request(messages, max_tokens, stream=False))
        content = completion.choices[0].message.content if completion.choices else None
        return (content or "").strip()

    def chat_stream(self, messages: Sequence[Message], max_tokens: int | None = None) -> Iterator[str]:
        """Yield text deltas from a streaming chat completion."""
        stream = self.client.chat.completions.create(**self._request(messages, max_tokens, stream=True))
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    def generate(self, prompt: str, system: str | None = None, max_tokens: int | None = None) -> str:
        """Single-prompt text generation."""
        messages: list[Message] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, max_tokens=max_tokens)


def safe_error_message(exc: BaseException) -> str:
    """Map an exception to a short message that is safe to return to API clients."""
    name = type(exc).__name__
    if isinstance(exc, AzureFoundryNotConfiguredError):
        return "Azure Foundry is not configured: set AZURE_FOUNDRY_ENDPOINT and AZURE_FOUNDRY_API_KEY."
    if "RateLimit" in name:
        return "The language model is rate limited. Please retry shortly."
    if "Authentication" in name or "PermissionDenied" in name:
        return "The language model rejected the service credentials."
    if "Timeout" in name:
        return "The language model request timed out."
    if "Connection" in name:
        return "The language model provider could not be reached."
    if "BadRequest" in name:
        return "The language model rejected the request."
    if "NotFound" in name:
        return "The configured model deployment was not found."
    return "The agent failed to process the request."

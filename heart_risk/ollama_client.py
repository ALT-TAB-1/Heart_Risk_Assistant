"""Serialized local Ollama requests with explicit timeout and offline errors."""

from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request
from typing import Any


class OllamaError(RuntimeError):
    """Base error for local model requests."""


class OllamaUnavailable(OllamaError):
    """The local Ollama service could not be reached."""


class OllamaTimeout(OllamaError):
    """The local model did not respond before the configured timeout."""


_REQUEST_LOCK = threading.Lock()


class OllamaClient:
    def __init__(
        self,
        host: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        keep_alive: str | None = None,
        num_ctx: int | None = None,
    ) -> None:
        self.host = (host or os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
        self.timeout = float(timeout or os.getenv("OLLAMA_TIMEOUT", "90"))
        self.keep_alive = keep_alive or os.getenv("OLLAMA_KEEP_ALIVE", "5m")
        self.num_ctx = int(num_ctx or os.getenv("OLLAMA_NUM_CTX", "4096"))
        if not 4096 <= self.num_ctx <= 8192:
            raise ValueError("OLLAMA_NUM_CTX must be between 4096 and 8192")
        if self.timeout <= 0:
            raise ValueError("OLLAMA_TIMEOUT must be greater than zero")

    def chat(
        self,
        prompt: str,
        *,
        image: bytes | None = None,
        response_schema: dict[str, Any] | None = None,
        temperature: float = 0,
    ) -> str:
        message: dict[str, Any] = {"role": "user", "content": prompt}
        if image is not None:
            import base64

            message["images"] = [base64.b64encode(image).decode("ascii")]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [message],
            "stream": False,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": temperature, "num_ctx": self.num_ctx},
        }
        if response_schema is not None:
            payload["format"] = response_schema
        request = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _REQUEST_LOCK:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    result = json.loads(response.read().decode("utf-8"))
        except (TimeoutError, urllib.error.URLError) as exc:
            if isinstance(exc, TimeoutError) or isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError):
                raise OllamaTimeout(
                    "The local AI request timed out. Try again or increase OLLAMA_TIMEOUT."
                ) from exc
            raise OllamaUnavailable(
                "AI assistant offline. Start Ollama locally to enable AI features."
            ) from exc
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise OllamaUnavailable(
                "AI assistant offline. Start Ollama locally to enable AI features."
            ) from exc
        try:
            return str(result["message"]["content"])
        except (KeyError, TypeError) as exc:
            raise OllamaError("Ollama returned an unexpected response.") from exc

    def available(self, timeout: float = 2.0) -> bool:
        request = urllib.request.Request(f"{self.host}/api/tags", method="GET")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.status != 200:
                    return False
                tags = json.loads(response.read().decode("utf-8"))
            return any(
                item.get("name") == self.model
                for item in tags.get("models", [])
                if isinstance(item, dict)
            )
        except (OSError, TimeoutError, urllib.error.URLError, json.JSONDecodeError):
            return False

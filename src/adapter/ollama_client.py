"""Shared Ollama HTTP client used by adapter implementations."""

import json
import urllib.request

from src.ports.query import QueryError


def ollama_chat(host: str, model: str, messages: list[dict[str, object]], *, schema: dict[str, object], timeout: float) -> str:
    """POST a chat request to Ollama and return the message content."""
    body = {"model": model, "messages": messages, "stream": False, "format": schema, "options": {"temperature": 0, "num_ctx": 1024}}
    request = urllib.request.Request(f"{host.rstrip('/')}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return str(json.loads(response.read())["message"]["content"])
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise QueryError(f"Ollama gagal atau respons rusak ({type(exc).__name__})") from exc

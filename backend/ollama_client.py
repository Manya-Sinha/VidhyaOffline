import asyncio
import json
import os
from collections.abc import AsyncIterator
from typing import Any
from weakref import WeakKeyDictionary

import httpx

_clients_by_loop: WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = WeakKeyDictionary()


DEFAULT_OLLAMA_MODEL = "gemma2:2b"


def _default_model_name() -> str:
    return (os.getenv("LLM_MODEL") or DEFAULT_OLLAMA_MODEL).strip() or DEFAULT_OLLAMA_MODEL


def _ollama_base_url() -> str:
    raw = os.getenv("LLM_API", "http://localhost:11434/api/chat").strip()
    for suffix in ("/api/chat", "/api/generate", "/api/tags"):
        if raw.endswith(suffix):
            return raw[: -len(suffix)]
    return raw.rstrip("/")


def get_ollama_client() -> httpx.AsyncClient:
    loop = asyncio.get_running_loop()
    client = _clients_by_loop.get(loop)
    if client is None or client.is_closed:
        # Local Ollama calls must bypass any system HTTP_PROXY/HTTPS_PROXY.
        client = httpx.AsyncClient(
            trust_env=False,
            timeout=httpx.Timeout(300.0, connect=10.0),
            limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
        )
        _clients_by_loop[loop] = client
    return client


async def close_ollama_client() -> None:
    try:
        loop = asyncio.get_running_loop()
        client = _clients_by_loop.pop(loop, None)
        if client is not None and not client.is_closed:
            await client.aclose()
    except RuntimeError:
        pass


def _build_chat_payload(
    messages: list[dict[str, str]],
    *,
    stream: bool,
    model_override: str | None = None,
    response_format: Any = None,
    num_predict: int = 512,
    temperature: float = 0.35,
    repeat_penalty: float = 1.12,
    num_ctx: int = 4096,
) -> tuple[str, dict[str, Any]]:
    llm_api = os.getenv("LLM_API", "http://localhost:11434/api/chat")
    default_model = _default_model_name()
    model = (model_override or "").strip() or default_model
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": stream,
        "keep_alive": "20m",
        "options": {
            "num_predict": num_predict,
            "num_ctx": num_ctx,
            "temperature": temperature,
            "repeat_penalty": repeat_penalty,
            "top_p": 0.9,
        },
    }
    if response_format is not None:
        payload["format"] = response_format
    return llm_api, payload


def _format_ollama_error(exc: Exception) -> str:
    if isinstance(exc, httpx.TimeoutException):
        return (
            "Local Ollama timed out on CPU before finishing generation. "
            "Try requesting fewer items (3–5) or entering a specific chapter/topic."
        )
    if isinstance(exc, httpx.ConnectError):
        return "Could not reach Ollama at http://localhost:11434. Ensure the Ollama app is running locally."
    if isinstance(exc, httpx.HTTPStatusError):
        body = (exc.response.text or "").strip()[:180]
        return f"Ollama returned HTTP {exc.response.status_code}" + (f": {body}" if body else "")
    msg = str(exc).strip()
    return msg or type(exc).__name__


async def call_ollama_chat(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    response_format: Any = None,
    num_predict: int = 512,
    temperature: float = 0.35,
    repeat_penalty: float = 1.12,
    num_ctx: int = 4096,
) -> str:
    llm_api, payload = _build_chat_payload(
        messages,
        stream=False,
        model_override=model,
        response_format=response_format,
        num_predict=num_predict,
        temperature=temperature,
        repeat_penalty=repeat_penalty,
        num_ctx=num_ctx,
    )
    client = get_ollama_client()
    try:
        resp = await client.post(llm_api, json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data.get("message", {}).get("content", "")
    except Exception as exc:
        raise RuntimeError(_format_ollama_error(exc)) from exc


async def stream_ollama_chat(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    num_predict: int = 820,
    temperature: float = 0.35,
    repeat_penalty: float = 1.15,
    num_ctx: int = 4096,
) -> AsyncIterator[str]:
    llm_api, payload = _build_chat_payload(
        messages,
        stream=True,
        model_override=model,
        num_predict=num_predict,
        temperature=temperature,
        repeat_penalty=repeat_penalty,
        num_ctx=num_ctx,
    )
    client = get_ollama_client()
    try:
        async with client.stream("POST", llm_api, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                delta = (chunk.get("message") or {}).get("content") or ""
                if delta:
                    yield delta
                if chunk.get("done"):
                    break
    except Exception as exc:
        raise RuntimeError(_format_ollama_error(exc)) from exc


async def list_local_ollama_models() -> dict[str, Any]:
    default_model = _default_model_name()
    tags_url = f"{_ollama_base_url()}/api/tags"
    try:
        client = get_ollama_client()
        resp = await client.get(tags_url, timeout=5.0)
        resp.raise_for_status()
        data = resp.json()
        models = [
            {
                "name": item.get("name", ""),
                "size": item.get("size", 0),
                "modifiedAt": item.get("modified_at", ""),
            }
            for item in (data.get("models") or [])
            if item.get("name") and "embed" not in item["name"].lower()
        ]
        return {"available": True, "defaultModel": default_model, "models": models}
    except Exception as exc:
        return {"available": False, "defaultModel": default_model, "models": [], "error": str(exc)}


async def warm_ollama() -> None:
    llm_api = os.getenv("LLM_API", "http://localhost:11434/api/chat")
    model = _default_model_name()
    try:
        client = get_ollama_client()
        await client.post(
            llm_api,
            json={
                "model": model,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "keep_alive": "20m",
                "options": {"num_predict": 1, "num_ctx": 512},
            },
            timeout=15.0,
        )
    except Exception:
        # Warmup is best-effort; if Ollama starts later, normal requests still work.
        pass

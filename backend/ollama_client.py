import asyncio
import os
from typing import Any
from weakref import WeakKeyDictionary

import httpx

_clients_by_loop: WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = WeakKeyDictionary()


def get_ollama_client() -> httpx.AsyncClient:
    loop = asyncio.get_running_loop()
    client = _clients_by_loop.get(loop)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(
            timeout=httpx.Timeout(240.0, connect=10.0),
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


async def call_ollama_chat(
    messages: list[dict[str, str]],
    *,
    response_format: Any = None,
    num_predict: int = 512,
    temperature: float = 0.35,
    repeat_penalty: float = 1.12,
    num_ctx: int = 4096,
) -> str:
    llm_api = os.getenv("LLM_API", "http://localhost:11434/api/chat")
    model = os.getenv("LLM_MODEL", "llama3.2:latest")
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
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

    client = get_ollama_client()
    resp = await client.post(llm_api, json=payload)
    resp.raise_for_status()
    data = resp.json()
    return data.get("message", {}).get("content", "")


async def warm_ollama() -> None:
    llm_api = os.getenv("LLM_API", "http://localhost:11434/api/chat")
    model = os.getenv("LLM_MODEL", "llama3.2:latest")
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

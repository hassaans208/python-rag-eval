"""Thin async client for laravel-rag-ollama's POST /api/ask."""

from __future__ import annotations

import time

import httpx

from rag_eval.models import AskResponse


async def ask(
    client: httpx.AsyncClient,
    base_url: str,
    question: str,
    tenant_key: str | None = None,
) -> tuple[AskResponse, float]:
    """Calls POST {base_url}/api/ask and returns (parsed response, latency_ms)."""

    headers = {"X-Tenant-Key": tenant_key} if tenant_key else {}

    start = time.perf_counter()
    response = await client.post(
        f"{base_url.rstrip('/')}/api/ask",
        json={"question": question},
        headers=headers,
    )
    latency_ms = (time.perf_counter() - start) * 1000

    response.raise_for_status()

    return AskResponse.model_validate(response.json()), latency_ms

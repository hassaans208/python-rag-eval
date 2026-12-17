"""Lightweight FastAPI wrapper exposing the eval harness as POST /eval/run,
guarded by a static API key. Demonstrates FastAPI + Pydantic request/response
validation around the same async runner used by the CLI.
"""

from __future__ import annotations

import os

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel

from rag_eval.models import GoldenSet, Summary
from rag_eval.runner import run_eval

app = FastAPI(title="rag-eval", description="Async RAG evaluation harness")


class EvalRunRequest(BaseModel):
    golden: GoldenSet
    base_url: str
    tenant_key: str | None = None
    concurrency: int = 5


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.environ.get("EVAL_API_KEY")

    if not expected:
        raise HTTPException(status_code=500, detail="EVAL_API_KEY is not configured on the server.")

    if x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/eval/run", response_model=Summary, dependencies=[Depends(require_api_key)])
async def run(payload: EvalRunRequest) -> Summary:
    return await run_eval(
        golden=payload.golden,
        base_url=payload.base_url,
        tenant_key=payload.tenant_key,
        concurrency=payload.concurrency,
    )

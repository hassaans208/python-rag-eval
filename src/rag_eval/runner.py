"""Async evaluation harness: reads a golden set, calls the RAG API
concurrently (bounded by an asyncio.Semaphore), validates every response
with Pydantic, and aggregates hit rate@5 / grounded pass rate / latency
percentiles.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx

from rag_eval.client import ask
from rag_eval.metrics import hit_rate_at_5, latency_percentiles, pass_rate
from rag_eval.models import CaseResult, GoldenCase, GoldenSet, Summary
from rag_eval.text import contains_any_keyword


def load_golden_set(path: str | Path) -> GoldenSet:
    data = json.loads(Path(path).read_text())

    return GoldenSet.model_validate(data)


async def run_case(
    client: httpx.AsyncClient,
    base_url: str,
    tenant_key: str | None,
    semaphore: asyncio.Semaphore,
    case: GoldenCase,
) -> CaseResult:
    async with semaphore:
        try:
            response, latency_ms = await ask(client, base_url, case.question, tenant_key)
        except (httpx.HTTPError, ValueError) as exc:
            return CaseResult(
                id=case.id,
                question=case.question,
                should_find=case.should_find,
                passed=False,
                latency_ms=0.0,
                error=str(exc),
            )

    hit: bool | None = None

    if case.should_find:
        titles = {c.document_title for c in response.citations if c.document_title}
        hit = case.expected_doc_title in titles if case.expected_doc_title else False

    if case.should_find:
        passed = response.grounded and contains_any_keyword(response.answer, case.expected_keywords)
    else:
        passed = not response.grounded

    return CaseResult(
        id=case.id,
        question=case.question,
        should_find=case.should_find,
        hit=hit,
        passed=passed,
        grounded=response.grounded,
        answer=response.answer,
        latency_ms=round(latency_ms, 1),
    )


async def run_eval(
    golden: GoldenSet,
    base_url: str,
    tenant_key: str | None = None,
    concurrency: int = 5,
    client: httpx.AsyncClient | None = None,
) -> Summary:
    owns_client = client is None
    client = client or httpx.AsyncClient(timeout=30.0)
    semaphore = asyncio.Semaphore(concurrency)

    try:
        results = list(
            await asyncio.gather(
                *(run_case(client, base_url, tenant_key, semaphore, case) for case in golden.cases)
            )
        )
    finally:
        if owns_client:
            await client.aclose()

    hits, hit_eligible, hit_rate = hit_rate_at_5(results)
    passes, p_rate = pass_rate(results)
    p50, p95 = latency_percentiles(results)

    return Summary(
        total_cases=len(results),
        hit_eligible=hit_eligible,
        hits=hits,
        hit_rate_at_5=round(hit_rate, 1),
        passes=passes,
        pass_rate=round(p_rate, 1),
        latency_p50_ms=round(p50, 1),
        latency_p95_ms=round(p95, 1),
        results=results,
    )


def format_summary_table(summary: Summary) -> str:
    rows = [("#", "Question", "Should Find", "Hit@5", "Pass", "Latency (ms)")]

    for r in summary.results:
        rows.append(
            (
                str(r.id),
                (r.question[:42] + "…") if len(r.question) > 42 else r.question,
                "yes" if r.should_find else "no",
                "n/a" if r.hit is None else ("hit" if r.hit else "miss"),
                "pass" if r.passed else "fail",
                f"{r.latency_ms:.1f}",
            )
        )

    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) for row in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))

    lines.append("")
    lines.append(f"Hit rate@5: {summary.hits}/{summary.hit_eligible} ({summary.hit_rate_at_5}%)")
    lines.append(f"Pass rate: {summary.passes}/{summary.total_cases} ({summary.pass_rate}%)")
    lines.append(f"Latency p50/p95: {summary.latency_p50_ms}ms / {summary.latency_p95_ms}ms")

    return "\n".join(lines)

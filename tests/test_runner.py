import httpx

from rag_eval.models import GoldenCase, GoldenSet
from rag_eval.runner import format_summary_table, load_golden_set, run_eval


def make_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://testserver")


async def test_run_eval_scores_hit_and_pass_for_an_answerable_case():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "success": True,
                "answer": "The Starter plan costs $19 per month.",
                "citations": [
                    {"ref": 1, "document_id": 1, "document_title": "Pricing", "chunk_id": 1, "excerpt": "..."}
                ],
                "grounded": True,
            },
        )

    golden = GoldenSet(
        cases=[
            GoldenCase(
                id=1,
                question="How much is Starter?",
                expected_doc_title="Pricing",
                expected_keywords=["19"],
                should_find=True,
            ),
        ]
    )

    summary = await run_eval(golden, "http://testserver", client=make_client(handler))

    assert summary.total_cases == 1
    assert summary.hits == 1
    assert summary.hit_rate_at_5 == 100.0
    assert summary.passes == 1
    assert summary.pass_rate == 100.0


async def test_run_eval_passes_unanswerable_case_only_when_fallback_is_returned():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "success": True,
                "answer": "I couldn't find relevant information in your documents to answer this question.",
                "citations": [],
                "grounded": False,
            },
        )

    golden = GoldenSet(
        cases=[
            GoldenCase(id=1, question="What is the capital of France?", should_find=False),
        ]
    )

    summary = await run_eval(golden, "http://testserver", client=make_client(handler))

    assert summary.hit_eligible == 0
    assert summary.passes == 1
    assert summary.pass_rate == 100.0


async def test_run_eval_fails_case_when_answer_misses_expected_keyword():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "success": True,
                "answer": "I'm not sure about the exact price.",
                "citations": [
                    {"ref": 1, "document_id": 1, "document_title": "Pricing", "chunk_id": 1, "excerpt": "..."}
                ],
                "grounded": True,
            },
        )

    golden = GoldenSet(
        cases=[
            GoldenCase(
                id=1,
                question="How much is Starter?",
                expected_doc_title="Pricing",
                expected_keywords=["19"],
                should_find=True,
            ),
        ]
    )

    summary = await run_eval(golden, "http://testserver", client=make_client(handler))

    assert summary.hits == 1  # retrieval found the right doc...
    assert summary.passes == 0  # ...but the generated answer didn't contain the expected fact


async def test_run_eval_records_an_error_result_instead_of_raising_on_http_failure():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"message": "boom"})

    golden = GoldenSet(cases=[GoldenCase(id=1, question="anything", should_find=True)])

    summary = await run_eval(golden, "http://testserver", client=make_client(handler))

    assert summary.total_cases == 1
    assert summary.results[0].error is not None
    assert summary.results[0].passed is False


async def test_run_eval_respects_concurrency_semaphore():
    import asyncio

    in_flight = 0
    max_in_flight = 0

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1

        return httpx.Response(200, json={"success": True, "answer": "ok", "citations": [], "grounded": False})

    transport = httpx.MockTransport(slow_handler)
    client = httpx.AsyncClient(transport=transport, base_url="http://testserver")

    golden = GoldenSet(cases=[GoldenCase(id=i, question=f"q{i}", should_find=False) for i in range(10)])

    summary = await run_eval(golden, "http://testserver", client=client, concurrency=2)

    assert summary.total_cases == 10
    assert max_in_flight == 2


def test_load_golden_set_reads_cases_from_disk(tmp_path):
    path = tmp_path / "golden.json"
    path.write_text('{"cases": [{"id": 1, "question": "hi", "should_find": false}]}')

    golden = load_golden_set(path)

    assert len(golden.cases) == 1
    assert golden.cases[0].question == "hi"


def test_format_summary_table_includes_key_metrics():
    from rag_eval.models import CaseResult, Summary

    summary = Summary(
        total_cases=1,
        hit_eligible=1,
        hits=1,
        hit_rate_at_5=100.0,
        passes=1,
        pass_rate=100.0,
        latency_p50_ms=12.3,
        latency_p95_ms=45.6,
        results=[CaseResult(id=1, question="q", should_find=True, hit=True, passed=True, latency_ms=12.3)],
    )

    table = format_summary_table(summary)

    assert "Hit rate@5: 1/1 (100.0%)" in table
    assert "Pass rate: 1/1 (100.0%)" in table
    assert "12.3" in table

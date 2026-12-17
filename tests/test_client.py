import httpx
import pytest

from rag_eval.client import ask


def make_client(handler) -> httpx.AsyncClient:
    transport = httpx.MockTransport(handler)
    return httpx.AsyncClient(transport=transport, base_url="http://testserver")


async def test_ask_posts_question_and_parses_response():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)

        return httpx.Response(
            200,
            json={
                "success": True,
                "answer": "You get a 30 day refund.",
                "citations": [
                    {"ref": 1, "document_id": 1, "document_title": "Refunds", "chunk_id": 1, "excerpt": "..."}
                ],
                "grounded": True,
            },
        )

    client = make_client(handler)

    response, latency_ms = await ask(client, "http://testserver", "refund policy?", tenant_key="abc123")

    assert response.answer == "You get a 30 day refund."
    assert response.grounded is True
    assert response.citations[0].document_title == "Refunds"
    assert latency_ms >= 0
    assert captured["url"] == "http://testserver/api/ask"
    assert captured["headers"]["x-tenant-key"] == "abc123"


async def test_ask_raises_on_http_error_status():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"message": "boom"})

    client = make_client(handler)

    with pytest.raises(httpx.HTTPStatusError):
        await ask(client, "http://testserver", "anything", tenant_key=None)


async def test_ask_omits_tenant_header_when_not_provided():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["has_header"] = "x-tenant-key" in request.headers

        return httpx.Response(200, json={"success": True, "answer": "ok", "citations": [], "grounded": False})

    client = make_client(handler)

    await ask(client, "http://testserver", "anything", tenant_key=None)

    assert captured["has_header"] is False

from pathlib import Path

from fastapi.testclient import TestClient

from footnote import server
from footnote.edgar import build_fact_table, load_fixture
from footnote.filings import load_text_fixture
from footnote.retrieval import Index

FIX = Path(__file__).parent / "fixtures"
FACTS = build_fact_table(load_fixture(FIX / "example_corp.json"))
INDEX = Index(load_text_fixture(FIX / "example_10k.txt")["passages"])


def client(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(server, "_load", lambda ticker: ("Example Corp", FACTS, INDEX, {"accession": "x", "filed": "2025-02-15", "url": ""}))
    server._hits.clear()
    return TestClient(server.app)


def test_research_endpoint(monkeypatch):
    c = client(monkeypatch)
    assert c.get("/api/info").json()["is_stub"] is True
    r = c.post("/api/research", json={"ticker": "EXMP", "question": "How much did revenue grow in FY2024?"})
    assert r.status_code == 200
    body = r.json()
    assert body["run"]["verified"] and abs(body["run"]["headline_value"] - 25.0) < 0.01
    assert set(body["facts"]) == {"revenue:FY2024", "revenue:FY2023"}  # only the cited facts are returned
    assert c.post("/api/research", json={"ticker": "bad ticker!", "question": "hello there"}).status_code == 422


def test_eval_endpoints_and_rate_limit(monkeypatch):
    c = client(monkeypatch)
    assert c.post("/api/evals/EXMP").json()["pass_rate"] == 1.0
    adv = c.post("/api/evals/_adversarial").json()
    assert adv["by_kind"]["injection"] == {"passed": 1, "total": 1}
    assert c.post("/api/evals/bad$").status_code == 422
    monkeypatch.setattr(server, "DAILY_LIMIT", 1)
    assert c.post("/api/evals/EXMP").status_code == 429


def test_index_served(monkeypatch):
    assert "Footnote" in client(monkeypatch).get("/").text


def test_upstream_failure_becomes_a_readable_502(monkeypatch):
    import httpx

    def boom(*a, **k):
        req = httpx.Request("POST", "https://api.example.com/v1/messages")
        raise httpx.HTTPStatusError("x", request=req, response=httpx.Response(401, request=req))

    c = client(monkeypatch)
    monkeypatch.setattr(server, "research_any", boom)
    r = c.post("/api/research", json={"ticker": "EXMP", "question": "How much did revenue grow?"})
    assert r.status_code == 502 and "API key was rejected" in r.json()["detail"]

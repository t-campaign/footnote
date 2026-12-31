"""HTTP API + single-page UI. Runs locally with uvicorn and on Vercel as a Python function."""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
import httpx
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from .agents import PROFILES, Cascade, research_any
from .cost import PRICES
from .edgar import build_fact_table, fetch_company_facts, load_fixture, lookup_cik
from .evals import run_evals
from .filings import fetch_latest_10k, load_text_fixture
from .models import AnthropicModel, Model, default_model
from .retrieval import Index

app = FastAPI(title="Footnote")
ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "tests" / "fixtures"
DAILY_LIMIT = int(os.environ.get("FOOTNOTE_DAILY_LIMIT", "40"))  # per IP; the key behind this demo is paid for
_hits: dict[str, list[float]] = defaultdict(list)


@app.exception_handler(httpx.HTTPStatusError)
def upstream_error(request: Request, exc: httpx.HTTPStatusError) -> JSONResponse:
    """Turn a failed call to the model provider or the SEC into a readable error, not a bare 500."""
    host, code = exc.request.url.host, exc.response.status_code
    hint = {401: "the API key was rejected", 403: "access was refused", 404: "the model or resource was not found",
            429: "the rate limit was hit"}.get(code, "the service returned an error")
    return JSONResponse({"detail": f"{host}: {hint} (HTTP {code})."}, status_code=502)


def _limit(request: Request) -> None:
    ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0].strip()
    now = time.time()
    _hits[ip] = [t for t in _hits[ip] if now - t < 86400]
    if len(_hits[ip]) >= DAILY_LIMIT:
        raise HTTPException(429, "Daily demo limit reached. Clone the repo to run it with your own key.")
    _hits[ip].append(now)


def _models() -> list[str]:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return [m.strip() for m in os.environ.get("FOOTNOTE_MODELS", "claude-sonnet-5-6,claude-haiku-5-5").split(",") if m.strip()]
    return [default_model().name]


def _model(name: str | None):
    if name and os.environ.get("ANTHROPIC_API_KEY"):
        if name == "cascade":
            return Cascade(AnthropicModel("claude-haiku-5-5"), AnthropicModel("claude-sonnet-5-6"))
        if name not in _models():
            raise HTTPException(422, "Unknown model.")
        return AnthropicModel(name)
    return default_model()


@lru_cache(maxsize=16)
def _load(ticker: str) -> tuple[str, dict, Index, dict]:
    try:
        cik, name = lookup_cik(ticker)
    except KeyError:
        raise HTTPException(404, f"Unknown ticker {ticker!r}. Use a US-listed company that files with the SEC.")
    facts = build_fact_table(fetch_company_facts(cik))
    if not facts:
        raise HTTPException(422, f"{name} has no annual US-GAAP facts in SEC data.")
    try:
        filing = fetch_latest_10k(cik)
    except Exception:  # numbers still work without the filing text
        filing = {"accession": "", "filed": "", "url": "", "passages": []}
    return name, facts, Index(filing["passages"]), {k: filing[k] for k in ("accession", "filed", "url")}


@lru_cache(maxsize=1)
def _fixture() -> tuple[str, dict, Index]:
    return ("Example Corp", build_fact_table(load_fixture(FIX / "example_corp.json")),
            Index(load_text_fixture(FIX / "example_10k.txt")["passages"]))


def _profile(name: str | None):
    if name and name not in PROFILES:
        raise HTTPException(422, "Unknown profile.")
    return PROFILES[name or "lean"]


class Ask(BaseModel):
    ticker: str = Field(min_length=1, max_length=8, pattern=r"^[A-Za-z.\-]+$")
    question: str = Field(min_length=5, max_length=300)
    model: str | None = Field(default=None, max_length=80)
    profile: str | None = Field(default=None, max_length=12)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (ROOT / "web" / "index.html").read_text()


@app.get("/api/benchmarks")
def benchmarks() -> JSONResponse:
    """Measured results recorded from this deployment; the page renders them and anyone can re-run them."""
    return JSONResponse(json.loads((ROOT / "web" / "benchmarks.json").read_text()))


@app.get("/api/info")
def info() -> dict:
    m = default_model()
    real = bool(os.environ.get("ANTHROPIC_API_KEY"))
    return {"model": m.name, "is_stub": m.name.startswith("stub"), "models": _models() + (["cascade"] if real else []),
            "profiles": list(PROFILES), "prices_usd_per_million": PRICES}


@app.post("/api/research")
def api_research(body: Ask, request: Request) -> dict:
    _limit(request)
    name, facts, idx, filing = _load(body.ticker.upper())
    run = research_any(body.question, name, facts, _model(body.model), idx, _profile(body.profile))
    cited = {i for c in run.claims for i in c.get("fact_ids", [])}
    return {"run": run.to_dict(), "facts": {k: v for k, v in facts.items() if k in cited}, "filing": filing}


@app.post("/api/evals/{ticker}")
def api_evals(ticker: str, request: Request, model: str | None = None, profile: str | None = None) -> dict:
    _limit(request)
    if ticker == "_adversarial":  # synthetic company whose filing text contains a planted instruction
        name, facts, idx = _fixture()
        return run_evals(name, facts, _model(model), idx, adversarial=True, profile=_profile(profile))
    if not ticker.replace(".", "").replace("-", "").isalpha() or len(ticker) > 8:
        raise HTTPException(422, "Invalid ticker.")
    name, facts, idx, _ = _load(ticker.upper())
    return run_evals(name, facts, _model(model), idx, profile=_profile(profile))

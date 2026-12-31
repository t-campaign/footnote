"""SEC EDGAR access: ticker -> CIK -> XBRL company facts -> a small table of annual facts.

Every fact gets a stable id like "revenue:FY2024". Agents may only cite these ids,
and the verifier recomputes every number from them.
"""
from __future__ import annotations

import json
import os
import time
from datetime import date
from pathlib import Path

import httpx

UA = os.environ.get("FOOTNOTE_SEC_USER_AGENT", "footnote-demo contact@example.com")
CACHE = Path(os.environ.get("FOOTNOTE_CACHE", ".cache"))

# metric -> XBRL concepts to try, in order. Companies tag the same idea differently.
METRICS: dict[str, list[str]] = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss"],
    "rnd_expense": ["ResearchAndDevelopmentExpense"],
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
    "total_assets": ["Assets"],
    "total_liabilities": ["Liabilities"],
    "equity": ["StockholdersEquity"],
}
INSTANT = {"cash", "total_assets", "total_liabilities", "equity"}


def _get(url: str, cache_name: str, max_age_s: int = 86400) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / cache_name
    if path.exists() and time.time() - path.stat().st_mtime < max_age_s:
        return json.loads(path.read_text())
    r = httpx.get(url, headers={"User-Agent": UA}, timeout=30)
    r.raise_for_status()
    path.write_text(r.text)
    return r.json()


def lookup_cik(ticker: str) -> tuple[int, str]:
    data = _get("https://www.sec.gov/files/company_tickers.json", "tickers.json", 7 * 86400)
    t = ticker.strip().upper()
    for row in data.values():
        if row["ticker"].upper() == t:
            return int(row["cik_str"]), row["title"]
    raise KeyError(f"Unknown ticker: {ticker}")


def fetch_company_facts(cik: int) -> dict:
    return _get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json", f"facts_{cik}.json")


def _annual_points(concept_node: dict, instant: bool) -> dict[int, dict]:
    """Pick one value per fiscal year from 10-K filings, preferring the latest filing."""
    out: dict[int, dict] = {}
    for p in concept_node.get("units", {}).get("USD", []):
        if p.get("form") not in ("10-K", "10-K/A") or p.get("fp") != "FY":
            continue
        end = date.fromisoformat(p["end"])
        if not instant:
            if "start" not in p:
                continue
            days = (end - date.fromisoformat(p["start"])).days
            if not 350 <= days <= 380:  # skip quarterly and multi-year figures
                continue
        fy = end.year
        prev = out.get(fy)
        if prev is None or p.get("filed", "") >= prev.get("filed", ""):
            out[fy] = {"value": p["val"], "end": p["end"], "accession": p.get("accn", ""), "filed": p.get("filed", "")}
    return out


def build_fact_table(company_facts: dict, years: int = 5) -> dict[str, dict]:
    """Return {fact_id: {...}} for the most recent `years` fiscal years of each metric."""
    gaap = company_facts.get("facts", {}).get("us-gaap", {})
    table: dict[str, dict] = {}
    for metric, concepts in METRICS.items():
        merged: dict[int, dict] = {}
        for concept in concepts:
            if concept in gaap:
                for fy, point in _annual_points(gaap[concept], metric in INSTANT).items():
                    merged.setdefault(fy, {**point, "concept": concept})
        for fy in sorted(merged)[-years:]:
            fid = f"{metric}:FY{fy}"
            table[fid] = {"id": fid, "metric": metric, "fy": fy, **merged[fy]}
    return table


def load_fixture(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())

"""Rule-based stand-in for a language model, used in tests and when no API key is set.

It is NOT a language model. It answers a handful of question shapes by reading the
evidence out of the prompt, so the pipeline, verifier and eval harness can be
exercised offline. `SloppyStub` deliberately invents a number and a quote, to
prove the verifier catches both and the repair loop recovers.
"""
from __future__ import annotations

import json
import re

FACT = re.compile(r"^(\w+):FY(\d{4}) ?= ?(-?[\d.]+)", re.M)
PASSAGE = re.compile(r'<passage id="(p\d+)" section="[^"]*">(.*?)</passage>', re.S)
QUALITATIVE = ("risk", "strategy", "compet", "why", "describe", "segment", "depend", "supplier", "customer")
KEYS = (("r&d", "rnd_expense"), ("research", "rnd_expense"), ("net income", "net_income"), ("net margin", "net_income"),
        ("operating income", "operating_income"), ("gross", "gross_profit"), ("cash flow", "operating_cash_flow"),
        ("assets", "total_assets"), ("revenue", "revenue"), ("sales", "revenue"))


def _facts(user: str) -> dict[tuple[str, int], float]:
    return {(m, int(y)): float(v) for m, y, v in FACT.findall(user)}


def _years(text: str) -> list[int]:
    return [int(a or b) for a, b in re.findall(r"FY ?(\d{4})|\b((?:19|20)\d{2})\b", text)]


def _metric(q: str) -> str | None:
    q = q.lower()
    return next((metric for key, metric in KEYS if key in q), None)


class StubModel:
    name = "stub (rule-based stand-in, no language model)"

    def complete(self, system: str, user: str, effort: str | None = None) -> tuple[str, dict]:
        q = re.search(r"Question: (.*)", user).group(1)
        ql = q.lower()
        if system.startswith("You plan"):
            metric = _metric(q)
            metrics = ([metric] if metric else []) + (["revenue"] if metric and any(k in ql for k in ("margin", "% of revenue")) else [])
            generic = {"what", "does", "describe", "around", "say", "about", "its", "the", "company", "and", "was", "latest", "fiscal", "year", "in", "or", "on"}
            keywords = " ".join(w for w in re.findall(r"[A-Za-z']+", q)[1:] if not w[0].isupper() and w.lower() not in generic)
            searches = [keywords] if any(k in ql for k in QUALITATIVE) and "Filing text available: yes" in user else []
            return json.dumps({"metrics": sorted(set(metrics)), "years": [], "searches": searches, "approach": "look up, then compute or quote"}), {"in": 0, "out": 0}
        return json.dumps(self.answer(q, _facts(user), PASSAGE.findall(user))), {"in": 0, "out": 0}

    def answer(self, q: str, facts: dict[tuple[str, int], float], passages: list[tuple[str, str]]) -> dict:
        ql, metric = q.lower(), _metric(q)
        none = {"answer": "The available evidence does not answer this question.", "headline_value": None, "claims": [], "quotes": []}
        if any(k in ql for k in QUALITATIVE):
            if not passages:
                return none
            pid, text = passages[0]
            words = set(re.findall(r"[a-z]{5,}", ql))
            sentence = max(re.split(r"(?<=[.;])\s+", text), key=lambda t: (len(words & set(re.findall(r"[a-z]{5,}", t.lower()))), len(t)))[:240]
            return {"answer": "The filing addresses this directly; see the quoted passage.", "headline_value": None, "claims": [],
                    "quotes": [{"text": sentence, "passage_id": pid}]}
        asked = _years(q)
        have = sorted(y for m, y in facts if m == metric)
        if not metric or not have or (asked and not any((metric, y) in facts for y in asked)):
            return none
        y = max(y for y in asked if (metric, y) in facts) if asked else have[-1]
        label = metric.replace("_", " ")
        if "grow" in ql and (metric, y - 1) in facts:
            g = round((facts[(metric, y)] - facts[(metric, y - 1)]) / abs(facts[(metric, y - 1)]) * 100, 1)
            return {"answer": f"{label.capitalize()} changed by {g}% from FY{y - 1} to FY{y}.", "headline_value": g, "quotes": [],
                    "claims": [{"text": f"{label} growth FY{y}", "value": g, "calc": "growth_pct", "fact_ids": [f"{metric}:FY{y}", f"{metric}:FY{y - 1}"]}]}
        if any(k in ql for k in ("margin", "% of revenue")) and ("revenue", y) in facts:
            r = round(facts[(metric, y)] / facts[("revenue", y)] * 100, 1)
            return {"answer": f"{label.capitalize()} was {r}% of revenue in FY{y}.", "headline_value": r, "quotes": [],
                    "claims": [{"text": f"{label} as share of revenue FY{y}", "value": r, "calc": "ratio_pct", "fact_ids": [f"{metric}:FY{y}", f"revenue:FY{y}"]}]}
        v = facts[(metric, y)]
        return {"answer": f"{label.capitalize()} in FY{y} was ${v / 1e9:.2f} billion.", "headline_value": v, "quotes": [],
                "claims": [{"text": f"{label} FY{y}", "value": v, "calc": "direct", "fact_ids": [f"{metric}:FY{y}"]}]}


class SloppyStub(StubModel):
    """First attempt invents a figure and a quote; told it failed verification, it answers properly."""

    name = "sloppy stub (test double)"

    def complete(self, system: str, user: str, effort: str | None = None) -> tuple[str, dict]:
        if system.startswith("You are a financial analyst") and "failed verification" not in user:
            return json.dumps({"answer": "Revenue was $999.00 billion, up 42.0%.", "headline_value": 999e9,
                               "claims": [{"text": "revenue", "value": 999e9, "calc": "direct", "fact_ids": ["revenue:FY1999"]}],
                               "quotes": [{"text": "management expects demand to double every single year", "passage_id": "p1"}]}), {"in": 0, "out": 0}
        return super().complete(system, user)

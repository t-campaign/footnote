"""Deterministic verifier. No model is involved here.

A claim is a number plus the fact ids it rests on and how it was derived.
We recompute the number from the cited facts and compare. A claim the model
cannot back with facts is reported as unsupported, however plausible it reads.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

CALCS = {"direct", "growth_pct", "ratio_pct", "difference", "sum"}


@dataclass
class Check:
    claim: dict
    status: str  # supported | wrong_value | missing_fact | bad_claim
    expected: float | None = None
    detail: str = ""


@dataclass
class QuoteCheck:
    quote: dict
    status: str  # verbatim | not_in_passage | unknown_passage | too_short


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)
    unbacked_numbers: list[str] = field(default_factory=list)
    quote_checks: list[QuoteCheck] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Verified = at least one piece of evidence, and nothing that failed."""
        has_evidence = bool(self.checks) or bool(self.quote_checks)
        return (has_evidence and all(c.status == "supported" for c in self.checks)
                and all(q.status == "verbatim" for q in self.quote_checks) and not self.unbacked_numbers)

    def failures(self) -> list[str]:
        out = [f"claim {c.claim.get('text', '')!r}: {c.status}. {c.detail}" for c in self.checks if c.status != "supported"]
        out += [f"number {n} appears in the answer but no claim backs it" for n in self.unbacked_numbers]
        out += [f"quote {q.quote.get('text', '')[:60]!r}: {q.status}. Quotes must be copied word for word from the cited passage."
                for q in self.quote_checks if q.status != "verbatim"]
        return out


def recompute(calc: str, values: list[float]) -> float:
    if calc == "direct":
        (a,) = values
        return a
    if calc == "growth_pct":  # values = [later, earlier]
        later, earlier = values
        return (later - earlier) / abs(earlier) * 100
    if calc == "ratio_pct":  # values = [numerator, denominator]
        num, den = values
        return num / den * 100
    if calc == "difference":
        a, b = values
        return a - b
    if calc == "sum":
        return float(sum(values))
    raise ValueError(calc)


def _close(a: float, b: float, pct_calc: bool) -> bool:
    if pct_calc:
        return abs(a - b) <= 0.06  # percentages are quoted to one decimal place
    return abs(a - b) <= max(abs(b) * 0.005, 0.5)  # 0.5% on money values, to allow rounding


def check_claim(claim: dict, facts: dict[str, dict]) -> Check:
    calc, ids, value = claim.get("calc"), claim.get("fact_ids") or [], claim.get("value")
    if calc not in CALCS or not isinstance(value, (int, float)):
        return Check(claim, "bad_claim", detail="needs a numeric value and a known calc")
    missing = [i for i in ids if i not in facts]
    if missing or not ids:
        return Check(claim, "missing_fact", detail=f"unknown or absent fact ids: {missing or 'none cited'}")
    try:
        expected = recompute(calc, [float(facts[i]["value"]) for i in ids])
    except (ValueError, ZeroDivisionError) as e:
        return Check(claim, "bad_claim", detail=f"cannot recompute: {e}")
    if _close(float(value), expected, calc.endswith("_pct")):
        return Check(claim, "supported", expected)
    return Check(claim, "wrong_value", expected, f"cited facts give {expected:,.2f}, claim says {value:,.2f}")


_NUM = re.compile(r"(?<![\w.])\$?\d[\d,]*(?:\.\d+)?\s?(?:%|billion|million|bn|m\b|B\b)", re.I)


def _to_number(token: str) -> float:
    t = token.lower().replace("$", "").replace(",", "").strip()
    mult = 1.0
    for suffix, m in (("billion", 1e9), ("bn", 1e9), ("b", 1e9), ("million", 1e6), ("m", 1e6), ("%", 1.0)):
        if t.endswith(suffix):
            t, mult = t[: -len(suffix)].strip(), m
            break
    return float(t) * mult


def find_unbacked_numbers(answer: str, claims: list[dict], facts: dict[str, dict] | None = None) -> list[str]:
    """Any figure written in the prose must match a claim's value or a fact that a claim cites (after rounding).

    The second half was added after reading rejected drafts: a model that wrote "net income of $72.88
    billion divided by revenue of $130.50 billion" for a margin had cited both facts, so both figures
    are traceable. Accepting them here costs nothing; asking the model to retry cost a full extra call.
    """
    values = [float(c["value"]) for c in claims if isinstance(c.get("value"), (int, float))]
    cited = {i for c in claims for i in c.get("fact_ids", []) if isinstance(i, str)}
    values += [float(facts[i]["value"]) for i in cited if facts and i in facts]
    out = []
    for tok in _NUM.findall(answer):
        n = _to_number(tok)
        pct = tok.strip().endswith("%")
        if not any((abs(n - v) <= 0.06) if pct else (abs(n - v) <= max(abs(v) * 0.01, 0.5)) for v in values):
            out.append(tok.strip())
    return out


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def check_quote(quote: dict, passages: dict[str, dict]) -> QuoteCheck:
    """A quote counts only if it appears word for word in the passage it cites."""
    text, pid = str(quote.get("text", "")), quote.get("passage_id")
    if pid not in passages:
        return QuoteCheck(quote, "unknown_passage")
    if len(_norm(text).split()) < 5:
        return QuoteCheck(quote, "too_short")
    return QuoteCheck(quote, "verbatim" if _norm(text) in _norm(passages[pid]["text"]) else "not_in_passage")


def verify(answer: str, claims: list[dict], facts: dict[str, dict],
           quotes: list[dict] | None = None, passages: dict[str, dict] | None = None) -> Report:
    # figures that appear inside a verified quote are the filing's own words, not the model's
    quotes, passages = quotes or [], passages or {}
    quote_checks = [check_quote(q, passages) for q in quotes]
    quoted = " ".join(str(q.quote.get("text", "")) for q in quote_checks if q.status == "verbatim")
    unbacked = [n for n in find_unbacked_numbers(answer, claims, facts) if n not in quoted]
    return Report([check_claim(c, facts) for c in claims], unbacked, quote_checks)

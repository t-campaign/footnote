"""Latest 10-K text -> passages with stable ids, so prose claims can cite exact sources."""
from __future__ import annotations

import html
import re
from pathlib import Path

import httpx

from .edgar import CACHE, UA, _get

ITEM = re.compile(r"^\s*item\s+(\d{1,2}[ab]?)\s*[.:\-–—]", re.I)
ITEM_NAMES = {"1": "Business", "1a": "Risk Factors", "7": "Management's Discussion and Analysis", "7a": "Market Risk", "8": "Financial Statements"}


def html_to_text(doc: str) -> str:
    doc = re.sub(r"(?is)<(script|style|ix:header)[^>]*>.*?</\1>", " ", doc)
    doc = re.sub(r"(?i)<(br|/p|/div|/tr|/li|/h\d)[^>]*>", "\n", doc)
    doc = html.unescape(re.sub(r"<[^>]+>", " ", doc)).replace("\xa0", " ")
    return "\n".join(re.sub(r"[ \t]+", " ", ln).strip() for ln in doc.splitlines())


def split_passages(text: str, target: int = 900) -> list[dict]:
    """Group paragraphs into ~`target`-character passages, tracking which 10-K item they sit in."""
    passages, buf, section = [], [], "Front matter"

    def flush() -> None:
        body = " ".join(buf).strip()
        if len(body) >= 80:  # drop page furniture
            passages.append({"id": f"p{len(passages) + 1}", "section": section, "text": body})
        buf.clear()

    for para in (p for p in text.split("\n") if p.strip()):
        m = ITEM.match(para)
        if m and len(para) < 120:
            flush()
            key = m.group(1).lower()
            section = f"Item {key.upper()}" + (f": {ITEM_NAMES[key]}" if key in ITEM_NAMES else "")
        if sum(len(b) for b in buf) + len(para) > target and buf:
            flush()
        buf.append(para.strip())
    flush()
    return passages


def fetch_latest_10k(cik: int) -> dict:
    sub = _get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", f"sub_{cik}.json")
    recent = sub["filings"]["recent"]
    for form, acc, doc, filed in zip(recent["form"], recent["accessionNumber"], recent["primaryDocument"], recent["filingDate"]):
        if form == "10-K":
            url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}"
            cached = CACHE / f"10k_{cik}_{acc}.txt"
            if cached.exists():
                text = cached.read_text()
            else:
                r = httpx.get(url, headers={"User-Agent": UA}, timeout=40, follow_redirects=True)
                r.raise_for_status()
                text = html_to_text(r.text)
                CACHE.mkdir(parents=True, exist_ok=True)
                cached.write_text(text)
            return {"accession": acc, "filed": filed, "url": url, "passages": split_passages(text)}
    return {"accession": "", "filed": "", "url": "", "passages": []}


def load_text_fixture(path: str | Path) -> dict:
    return {"accession": "fixture", "filed": "2025-02-15", "url": "", "passages": split_passages(Path(path).read_text())}

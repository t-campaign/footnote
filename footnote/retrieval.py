"""BM25 over filing passages. Small, dependency-free and inspectable.

Lexical search suits filings: the questions and the documents share exact terms
("export controls", "goodwill impairment"), and results are explainable.
"""
from __future__ import annotations

import math
import re
from collections import Counter

STOP = set("a an and are as at be by for from has have in is it its of on or that the this to was were will with we our us not which may could would".split())
TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]


class Index:
    def __init__(self, passages: list[dict], k1: float = 1.5, b: float = 0.75):
        self.passages, self.k1, self.b = passages, k1, b
        self.tf = [Counter(tokenize(p["text"])) for p in passages]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = (sum(self.len) / len(self.len)) if self.len else 0.0
        df = Counter(t for c in self.tf for t in c)
        n = len(passages)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, k: int = 4, section: str | None = None) -> list[dict]:
        q = tokenize(query)
        scored = []
        for i, tf in enumerate(self.tf):
            if section and section.lower() not in self.passages[i]["section"].lower():
                continue
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            if s > 0:
                scored.append((s, i))
        return [{**self.passages[i], "score": round(s, 3)} for s, i in sorted(scored, reverse=True)[:k]]

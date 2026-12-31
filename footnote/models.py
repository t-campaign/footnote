"""Model clients behind one interface: complete(system, user) -> (text, usage)."""
from __future__ import annotations

import json
import os
import re
from typing import Protocol

import httpx


class Model(Protocol):
    name: str

    def complete(self, system: str, user: str) -> tuple[str, dict]: ...


class AnthropicModel:
    def __init__(self, model: str | None = None):
        self.name = model or os.environ.get("FOOTNOTE_ANTHROPIC_MODEL", "claude-sonnet-5-6")
        self.key = os.environ["ANTHROPIC_API_KEY"]

    def complete(self, system: str, user: str) -> tuple[str, dict]:
        r = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": self.key, "anthropic-version": "2023-06-01"},
            json={"model": self.name, "max_tokens": 4000, "system": system, "messages": [{"role": "user", "content": user}]},
            timeout=120,
        )
        r.raise_for_status()
        d = r.json()
        u = d.get("usage", {})
        # a reply can open with non-text blocks (for example reasoning), so collect every text block
        text = "".join(b.get("text", "") for b in d.get("content", []) if b.get("type") == "text")
        return text, {"in": u.get("input_tokens", 0), "out": u.get("output_tokens", 0)}


class OpenAIModel:
    def __init__(self, model: str | None = None):
        self.name = model or os.environ["FOOTNOTE_OPENAI_MODEL"]
        self.key = os.environ["OPENAI_API_KEY"]

    def complete(self, system: str, user: str) -> tuple[str, dict]:
        r = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.key}"},
            json={"model": self.name, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
            timeout=120,
        )
        r.raise_for_status()
        d = r.json()
        u = d.get("usage", {})
        return d["choices"][0]["message"]["content"], {"in": u.get("prompt_tokens", 0), "out": u.get("completion_tokens", 0)}


def extract_json(text: str) -> dict:
    """Models wrap JSON in prose or code fences often enough that we parse defensively."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in model output")
    return json.loads(m.group(0))


def default_model() -> Model:
    choice = os.environ.get("FOOTNOTE_PROVIDER", "").lower()
    if choice == "openai" or (not choice and os.environ.get("OPENAI_API_KEY") and not os.environ.get("ANTHROPIC_API_KEY")):
        return OpenAIModel()
    if os.environ.get("ANTHROPIC_API_KEY"):
        return AnthropicModel()
    from .stub import StubModel  # no key configured: rule-based stand-in, clearly labelled in the UI

    return StubModel()

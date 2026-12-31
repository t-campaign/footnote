"""Model clients behind one interface: complete(system, user) -> (text, usage)."""
from __future__ import annotations

import json
import os
import re
from typing import Protocol

import httpx


class Model(Protocol):
    name: str

    def complete(self, system: str, user: str, effort: str | None = None) -> tuple[str, dict]: ...


class AnthropicModel:
    _untunable: set[str] = set()  # models that rejected the reasoning settings; remembered per process

    def __init__(self, model: str | None = None):
        self.name = model or os.environ.get("FOOTNOTE_ANTHROPIC_MODEL", "claude-sonnet-5-6")
        self.key = os.environ["ANTHROPIC_API_KEY"]

    def _reasoning(self, effort: str | None) -> dict:
        """How hard the model should think on this call. These models reason before answering and
        that reasoning is billed as output, so it is the first thing to budget per step.
        effort: None = provider default, "low", or "off" (skip reasoning where the model allows it)."""
        if not effort or self.name in self._untunable:
            return {}
        if effort == "off":
            if "haiku" in self.name:
                return {"thinking": {"type": "disabled"}}
            effort = "low"  # this model cannot switch reasoning off
        return {"thinking": {"type": "adaptive"}, "output_config": {"effort": effort}}

    def complete(self, system: str, user: str, effort: str | None = None) -> tuple[str, dict]:
        body = {"model": self.name, "max_tokens": 4000, "system": system, "messages": [{"role": "user", "content": user}]}
        tuned = self._reasoning(effort)
        headers = {"x-api-key": self.key, "anthropic-version": "2023-06-01"}
        r = httpx.post("https://api.anthropic.com/v1/messages", headers=headers, json={**body, **tuned}, timeout=120)
        if r.status_code == 400 and tuned:  # setting not supported by this model: fall back and stop trying
            self._untunable.add(self.name)
            tuned = {}
            r = httpx.post("https://api.anthropic.com/v1/messages", headers=headers, json=body, timeout=120)
        r.raise_for_status()
        d = r.json()
        u = d.get("usage", {})
        blocks = d.get("content", [])
        # a reply can open with non-text blocks (for example reasoning), so collect every text block
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        return text, {"in": u.get("input_tokens", 0), "out": u.get("output_tokens", 0),
                      "effort": effort if tuned else "default", "reasoned": any(b.get("type") != "text" for b in blocks)}


class OpenAIModel:
    def __init__(self, model: str | None = None):
        self.name = model or os.environ["FOOTNOTE_OPENAI_MODEL"]
        self.key = os.environ["OPENAI_API_KEY"]

    def complete(self, system: str, user: str, effort: str | None = None) -> tuple[str, dict]:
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

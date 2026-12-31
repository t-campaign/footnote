"""Token accounting. Prices are list prices in USD per million tokens (input, output),
taken from Anthropic's pricing page on 31 December 2026. Reasoning tokens are billed as output."""
from __future__ import annotations

PRICES: dict[str, tuple[float, float]] = {
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


def step_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    p_in, p_out = PRICES.get(model, (0.0, 0.0))
    return (tokens_in * p_in + tokens_out * p_out) / 1e6


def run_cost(steps) -> float:
    return sum(step_cost(s.model, s.tokens_in, s.tokens_out) for s in steps)

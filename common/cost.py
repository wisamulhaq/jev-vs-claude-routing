"""Cost from logged token counts and config/pricing.json (design doc 5.5)."""
from __future__ import annotations

from common.config import load_pricing


def cost_usd(system: str, input_tokens: int | None, output_tokens: int | None,
             pricing: dict | None = None) -> float:
    pricing = pricing or load_pricing()
    p = pricing["systems"][system]
    return (
        (input_tokens or 0) * p["input_per_million_tokens"]
        + (output_tokens or 0) * p["output_per_million_tokens"]
    ) / 1_000_000

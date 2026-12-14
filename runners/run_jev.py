"""Jev runner: builds the shared prompt, calls the adapter, validates, writes the 7.8 record fields."""
from __future__ import annotations

import time
from typing import Callable

from common.prompts import Templates, build_jev_prompt
from runners.base import BaseRunner, is_number, normalise
from runners.jev_adapter import JevAdapter, JevResult


def parse_jev_result(res: JevResult, choices: list[str]) -> dict:
    usage = res.usage or {}
    out = {
        "model_version": res.model_version,
        "predicted_label": None,
        "probabilities": None,
        "raw_scores": res.probabilities if isinstance(res.probabilities, dict) else None,
        "confidence": None,
        "reason": None,
        "flags": [],
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "error": None,
        "raw_response": res.raw,
    }
    probs = res.probabilities
    if (
        not isinstance(probs, dict)
        or set(probs) != set(choices)
        or not all(is_number(v) and v >= 0 for v in probs.values())
        or sum(probs.values()) <= 0
    ):
        out["error"] = "invalid_probabilities"
    else:
        out["probabilities"], off = normalise(probs, choices)
        if off:
            out["flags"].append("probabilities_renormalised")

    if res.choice not in choices:
        out["error"] = "invalid_label"
        return out
    out["predicted_label"] = res.choice
    if out["probabilities"] is not None:
        p = out["probabilities"]
        out["confidence"] = p[res.choice]
        if p[res.choice] < max(p.values()):
            out["flags"].append("route_score_mismatch")
    return out


class JevRunner(BaseRunner):
    system = "jev"

    def __init__(self, systems_cfg: dict, templates: Templates, pricing: dict,
                 adapter: JevAdapter | None = None, sleep: Callable[[float], None] = time.sleep):
        super().__init__(systems_cfg, pricing, sleep)
        self.templates = templates
        self.adapter = adapter or JevAdapter(systems_cfg["systems"]["jev"])

    def _api_call(self, text: str, presented: list[str]) -> JevResult:
        context, question, choices = build_jev_prompt(text, presented, self.templates)
        return self.adapter.decide(context, question, choices)

    def _parse(self, result: JevResult, presented: list[str]) -> dict:
        return parse_jev_result(result, presented)

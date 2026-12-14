"""Claude runner: forced route_decision tool, scores for every route (design doc 7.7)."""
from __future__ import annotations

import os
import time
from typing import Any, Callable

import anthropic

from common.prompts import Templates, build_claude_prompt, build_tool
from runners.base import BaseRunner, PermanentAPIError, TransientAPIError, is_number, normalise

TOOL_NAME = "route_decision"
# Opus 4.7 runs without thinking, at default effort and sampling, only when these are absent.
FORBIDDEN_PARAMS = {"thinking", "temperature", "top_p", "top_k", "effort", "output_config"}


def parse_claude_output(args: Any, presented: list[str]) -> dict:
    """Validate tool input per the 7.7 table. Returns record fields; never raises."""
    out = {
        "predicted_label": None,
        "probabilities": None,
        "raw_scores": None,
        "confidence": None,
        "reason": None,
        "flags": [],
        "error": None,
    }
    if not isinstance(args, dict):
        out["error"] = "invalid_scores"
        return out
    scores, route, reason = args.get("scores"), args.get("route"), args.get("reason")
    out["reason"] = reason if isinstance(reason, str) else None
    if isinstance(scores, dict):
        out["raw_scores"] = scores

    scores_ok = (
        isinstance(scores, dict)
        and set(scores) == set(presented)
        and all(is_number(v) and v >= 0 for v in scores.values())
    )
    if scores_ok and sum(scores.values()) == 0:
        scores_ok = False
    if not scores_ok:
        out["error"] = "invalid_scores"
    else:
        out["probabilities"], off = normalise(scores, presented)
        if off:
            out["flags"].append("scores_renormalised")

    if route not in presented:
        out["error"] = "invalid_label"
        return out
    out["predicted_label"] = route
    if out["probabilities"] is not None:
        p = out["probabilities"]
        out["confidence"] = p[route]
        if p[route] < max(p.values()):
            out["flags"].append("route_score_mismatch")
    return out


def make_client(cfg: dict) -> Any:
    if cfg.get("provider", "anthropic") != "anthropic":
        raise ValueError(f"unsupported claude provider {cfg.get('provider')!r}; only 'anthropic' is implemented")
    key = os.environ.get(cfg["api_key_env"])
    if not key:
        raise RuntimeError(f"environment variable {cfg['api_key_env']} is not set")
    # SDK retries are off: retries happen in BaseRunner so every attempt is logged and timed.
    return anthropic.Anthropic(api_key=key, max_retries=0, timeout=float(cfg.get("timeout_seconds", 120)))


class ClaudeRunner(BaseRunner):
    system = "claude-opus"

    def __init__(self, systems_cfg: dict, templates: Templates, pricing: dict,
                 client: Any = None, sleep: Callable[[float], None] = time.sleep):
        super().__init__(systems_cfg, pricing, sleep)
        self.cfg = systems_cfg["systems"]["claude-opus"]
        self.templates = templates
        self.model = self.cfg["model"]
        self.client = client or make_client(self.cfg)

    def request_kwargs(self, text: str, presented: list[str]) -> dict:
        system_prompt, user_message = build_claude_prompt(text, presented, self.templates)
        return {
            "model": self.model,
            "max_tokens": int(self.cfg["max_tokens"]),
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_message}],
            "tools": [build_tool(presented, self.templates.tool_template)],
            "tool_choice": {"type": "tool", "name": TOOL_NAME},
        }

    def _api_call(self, text: str, presented: list[str]) -> Any:
        try:
            return self.client.messages.create(**self.request_kwargs(text, presented))
        except anthropic.APITimeoutError:
            raise TransientAPIError("timeout: APITimeoutError") from None
        except anthropic.APIConnectionError as e:
            raise TransientAPIError(f"connection: {type(e).__name__}") from None
        except anthropic.APIStatusError as e:
            msg = f"{e.status_code}: {str(e.message)[:300]}"
            if e.status_code in (408, 409, 429) or e.status_code >= 500:
                raise TransientAPIError(msg) from None
            raise PermanentAPIError(msg) from None

    def _parse(self, resp: Any, presented: list[str]) -> dict:
        raw = resp.model_dump(mode="json") if hasattr(resp, "model_dump") else dict(resp)
        tool_use = next(
            (b for b in resp.content if getattr(b, "type", None) == "tool_use" and b.name == TOOL_NAME),
            None,
        )
        if tool_use is None:
            fields = {"predicted_label": None, "probabilities": None, "raw_scores": None,
                      "confidence": None, "reason": None, "flags": [], "error": "no_tool_use"}
        else:
            fields = parse_claude_output(tool_use.input, presented)
        fields.update({
            "model_version": resp.model,
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
            "raw_response": raw,
        })
        if getattr(resp, "stop_reason", None) == "max_tokens":
            fields["flags"].append("max_tokens")
        if any(getattr(b, "type", None) in ("thinking", "redacted_thinking") for b in resp.content):
            fields["flags"].append("thinking_present")
        return fields

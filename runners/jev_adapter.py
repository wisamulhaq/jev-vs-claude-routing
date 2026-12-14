"""Thin adapter for Jev via the TypeSafe System One API (design doc 7.6).

API reference: https://docs.typesafe.ai/api/system-one.md
POST {endpoint} with {"model", "state", "questions"}; a Choice question returns
{"choice", "confidence", "probabilities"} under the question id, plus "model" and "usage".
Retries are handled by the caller so each attempt can be logged and timed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import httpx

from common.config import load_systems
from runners.base import PermanentAPIError, TransientAPIError

QUESTION_ID = "route"
TRANSIENT_STATUS = {408, 409, 429, 529}


@dataclass
class JevResult:
    choice: str                      # one of the choices
    probabilities: dict[str, float]  # one entry per choice, as returned by Jev
    usage: dict                      # token counts exactly as the API reports them
    model_version: str               # model string the API returns
    raw: dict                        # full raw response


def build_request(model: str, context: str, question: str, choices: list[str]) -> dict:
    # Criteria descriptions are null: the route descriptions are already in the context,
    # which is the same instruction text Claude gets. Key order follows the presented order.
    return {
        "model": model,
        "state": context,
        "questions": {
            QUESTION_ID: {
                "type": "choice",
                "instructions": question,
                "criteria": {c: None for c in choices},
            }
        },
    }


class JevAdapter:
    def __init__(self, cfg: dict | None = None, api_key: str | None = None,
                 http_client: httpx.Client | None = None):
        cfg = cfg or load_systems()["systems"]["jev"]
        if cfg.get("provider") != "typesafe":
            raise ValueError(f"jev provider {cfg.get('provider')!r} is not implemented; only 'typesafe'")
        self.endpoint = cfg["endpoint"]
        self.model = cfg["model"]
        key = api_key or os.environ.get(cfg["api_key_env"])
        if not key:
            raise RuntimeError(f"environment variable {cfg['api_key_env']} is not set")
        self._headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        self._client = http_client or httpx.Client(timeout=float(cfg.get("timeout_seconds", 60)))

    def decide(self, context: str, question: str, choices: list[str]) -> JevResult:
        body = build_request(self.model, context, question, choices)
        try:
            resp = self._client.post(self.endpoint, json=body, headers=self._headers)
        except httpx.TimeoutException as e:
            raise TransientAPIError(f"timeout: {type(e).__name__}") from None
        except httpx.TransportError as e:
            raise TransientAPIError(f"connection: {type(e).__name__}") from None
        if resp.status_code in TRANSIENT_STATUS or resp.status_code >= 500:
            raise TransientAPIError(f"{resp.status_code}: {resp.text[:300]}")
        if resp.status_code >= 400:
            raise PermanentAPIError(f"{resp.status_code}: {resp.text[:300]}")
        try:
            raw = resp.json()
        except ValueError:
            raise PermanentAPIError(f"bad_json: {resp.text[:300]}") from None

        answer = (raw.get("answers") or {}).get(QUESTION_ID) or {}
        return JevResult(
            choice=answer.get("choice"),
            probabilities=answer.get("probabilities"),
            usage=raw.get("usage") or {},
            model_version=raw.get("model"),
            raw=raw,
        )

    def close(self) -> None:
        self._client.close()


_default: JevAdapter | None = None


def decide(context: str, question: str, choices: list[str]) -> JevResult:
    global _default
    if _default is None:
        _default = JevAdapter()
    return _default.decide(context, question, choices)

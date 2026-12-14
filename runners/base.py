"""Shared runner logic: retries, latency, cost and the result record (design doc 7.8, 7.9)."""
from __future__ import annotations

import time
from typing import Any, Callable

from common.cost import cost_usd
from common.dataset import model_view
from common.results import PROBABILITY_SOURCES, now_iso

SCORE_SUM_TOLERANCE = 0.01


class TransientAPIError(Exception):
    """429, 5xx, overload, timeout or connection failure: retried."""


class PermanentAPIError(Exception):
    """Any other API failure (4xx): not retried."""


def call_with_retries(fn: Callable[[], Any], max_retries: int, backoff: list[float],
                      sleep: Callable[[float], None] = time.sleep):
    """Return (result, latency_ms of the successful attempt, attempts, attempt_errors, error)."""
    attempts, attempt_errors = 0, []
    while True:
        attempts += 1
        t0 = time.perf_counter()
        try:
            result = fn()
        except TransientAPIError as e:
            attempt_errors.append({"attempt": attempts, "kind": "transient", "detail": str(e)[:500]})
            if attempts > max_retries:
                return None, None, attempts, attempt_errors, f"api_error:{_short(e)}"
            sleep(backoff[min(attempts - 1, len(backoff) - 1)])
            continue
        except PermanentAPIError as e:
            attempt_errors.append({"attempt": attempts, "kind": "permanent", "detail": str(e)[:500]})
            return None, None, attempts, attempt_errors, f"api_error:{_short(e)}"
        return result, (time.perf_counter() - t0) * 1000.0, attempts, attempt_errors, None


def _short(e: Exception) -> str:
    return str(e).split(":", 1)[0][:40] or type(e).__name__


def normalise(values: dict[str, float], order: list[str]) -> tuple[dict[str, float], bool]:
    """Return (values normalised to sum 1 in `order`, whether the raw sum was off by more than tolerance)."""
    total = sum(values[k] for k in order)
    return {k: values[k] / total for k in order}, abs(total - 1.0) > SCORE_SUM_TOLERANCE


def is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")


class BaseRunner:
    system: str = ""

    def __init__(self, systems_cfg: dict, pricing: dict, sleep: Callable[[float], None] = time.sleep):
        run = systems_cfg["run"]
        self.max_retries = int(run["max_retries"])
        self.backoff = [float(x) for x in run["retry_backoff_seconds"]]
        self.pricing = pricing
        self.sleep = sleep

    def _api_call(self, text: str, presented: list[str]) -> Any:
        raise NotImplementedError

    def _parse(self, result: Any, presented: list[str]) -> dict:
        raise NotImplementedError

    def run_call(self, item: dict, presented: list[str], order_id: str, repeat_idx: int, meta: dict) -> dict:
        view = model_view(item)
        result, latency_ms, attempts, attempt_errors, error = call_with_retries(
            lambda: self._api_call(view["text"], presented), self.max_retries, self.backoff, self.sleep
        )
        rec = {
            "run_id": meta["run_id"],
            "run_name": meta["run_name"],
            "system": self.system,
            "model_version": None,
            "prompt_version": meta["prompt_version"],
            "dataset_version": meta["dataset_version"],
            "item_id": item["id"],
            "test": item["test"],
            "variant": item["variant"],
            "repeat_idx": repeat_idx,
            "order_id": order_id,
            "options_presented": list(presented),
            "predicted_label": None,
            "probabilities": None,
            "probability_source": PROBABILITY_SOURCES[self.system],
            "raw_scores": None,
            "confidence": None,
            "reason": None,
            "flags": [],
            "input_tokens": None,
            "output_tokens": None,
            "cost_usd": 0.0,
            "latency_ms": latency_ms,
            "attempts": attempts,
            "error": error,
            "raw_response": None,
            "timestamp": now_iso(),
        }
        if error is None:
            rec.update(self._parse(result, presented))
            rec["cost_usd"] = cost_usd(self.system, rec["input_tokens"], rec["output_tokens"], self.pricing)
        if attempt_errors:
            rec["raw_response"] = {**(rec["raw_response"] or {}), "_failed_attempts": attempt_errors}
        return rec

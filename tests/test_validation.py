"""7.12 check 6: every row of the 7.7 validation table, plus Jev validation and retry handling."""
import httpx
import pytest

from runners.base import PermanentAPIError, TransientAPIError, call_with_retries
from runners.jev_adapter import JevResult
from runners.run_claude import parse_claude_output
from runners.run_jev import parse_jev_result
from tests.conftest import make_fake_jev_adapter, make_message

P = ["billing", "technical", "account_access", "sales"]


def scores(b=0.1, t=0.6, a=0.2, s=0.1):
    return {"billing": b, "technical": t, "account_access": a, "sales": s}


def test_valid():
    out = parse_claude_output({"scores": scores(), "route": "technical", "reason": "r"}, P)
    assert out["error"] is None and out["flags"] == []
    assert out["predicted_label"] == "technical"
    assert out["confidence"] == pytest.approx(0.6)
    assert list(out["probabilities"]) == P
    assert out["reason"] == "r"


def test_missing_key_keeps_valid_route():
    sc = scores()
    del sc["sales"]
    out = parse_claude_output({"scores": sc, "route": "technical", "reason": "r"}, P)
    assert out["error"] == "invalid_scores"
    assert out["predicted_label"] == "technical"
    assert out["probabilities"] is None and out["confidence"] is None


def test_extra_key():
    out = parse_claude_output({"scores": {**scores(), "other": 0.0}, "route": "technical", "reason": ""}, P)
    assert out["error"] == "invalid_scores" and out["predicted_label"] == "technical"


@pytest.mark.parametrize("bad", ["0.6", None, True, float("nan"), -0.1])
def test_non_numeric_or_negative(bad):
    out = parse_claude_output({"scores": scores(t=bad), "route": "technical", "reason": ""}, P)
    assert out["error"] == "invalid_scores"


def test_sum_point_nine_is_renormalised():
    raw = scores(b=0.1, t=0.5, a=0.2, s=0.1)  # sums to 0.9
    out = parse_claude_output({"scores": raw, "route": "technical", "reason": ""}, P)
    assert out["error"] is None
    assert out["flags"] == ["scores_renormalised"]
    assert out["raw_scores"] == raw
    assert sum(out["probabilities"].values()) == pytest.approx(1.0)
    assert out["confidence"] == pytest.approx(0.5 / 0.9)


def test_small_rounding_not_flagged():
    out = parse_claude_output({"scores": scores(b=0.1, t=0.6, a=0.2, s=0.105), "route": "technical", "reason": ""}, P)
    assert out["flags"] == [] and sum(out["probabilities"].values()) == pytest.approx(1.0)


def test_all_zeros():
    out = parse_claude_output({"scores": scores(0, 0, 0, 0), "route": "technical", "reason": ""}, P)
    assert out["error"] == "invalid_scores"
    assert out["predicted_label"] == "technical"


def test_route_score_mismatch():
    out = parse_claude_output({"scores": scores(), "route": "billing", "reason": ""}, P)
    assert out["error"] is None
    assert out["predicted_label"] == "billing"
    assert out["flags"] == ["route_score_mismatch"]
    assert out["confidence"] == pytest.approx(0.1)


def test_tie_is_not_mismatch():
    out = parse_claude_output({"scores": scores(0.4, 0.4, 0.1, 0.1), "route": "billing", "reason": ""}, P)
    assert out["flags"] == []


@pytest.mark.parametrize("route", ["refunds", None, 3])
def test_invalid_route(route):
    out = parse_claude_output({"scores": scores(), "route": route, "reason": ""}, P)
    assert out["error"] == "invalid_label"
    assert out["predicted_label"] is None


def test_invalid_route_on_two_option_item():
    out = parse_claude_output({"scores": {"billing": 0.5, "technical": 0.5}, "route": "sales", "reason": ""},
                              ["billing", "technical"])
    assert out["error"] == "invalid_label"


def test_claude_runner_no_tool_use_is_recorded(fake_runners, items):
    runners, _, client = fake_runners
    client.create = lambda **kw: make_message(None, content=[{"type": "text", "text": "hi"}])
    meta = {"run_id": "t", "run_name": "smoke", "prompt_version": "v1", "dataset_version": "v1.0"}
    rec = runners["claude-opus"].run_call(items[0], items[0]["options"], "canonical", 0, meta)
    assert rec["error"] == "no_tool_use" and rec["attempts"] == 1 and rec["predicted_label"] is None
    assert rec["input_tokens"] == 1100 and rec["cost_usd"] > 0


# --- Jev ---

def jev(choice="technical", probs=None):
    return JevResult(choice=choice, probabilities=probs if probs is not None else scores(),
                     usage={"input_tokens": 650, "output_tokens": 30}, model_version="jev-1.14.0", raw={})


def test_jev_valid():
    out = parse_jev_result(jev(), P)
    assert out["error"] is None and out["predicted_label"] == "technical"
    assert out["confidence"] == pytest.approx(0.6) and out["flags"] == []


def test_jev_unnormalised_stores_raw_and_normalised():
    raw = scores(b=0.2, t=1.2, a=0.4, s=0.2)
    out = parse_jev_result(jev(probs=raw), P)
    assert out["raw_scores"] == raw
    assert "probabilities_renormalised" in out["flags"]
    assert out["probabilities"]["technical"] == pytest.approx(0.6)


def test_jev_invalid_label():
    out = parse_jev_result(jev(choice="refunds"), P)
    assert out["error"] == "invalid_label" and out["predicted_label"] is None


def test_jev_probability_keys_mismatch():
    out = parse_jev_result(jev(probs={"billing": 1.0}), P)
    assert out["error"] == "invalid_probabilities"


def test_jev_probabilities_reordered_to_presented():
    probs = dict(reversed(list(scores().items())))
    out = parse_jev_result(jev(probs=probs), P)
    assert list(out["probabilities"]) == P


# --- retries ---

def test_transient_then_success():
    calls, sleeps = [], []

    def fn():
        calls.append(1)
        if len(calls) < 3:
            raise TransientAPIError("429: slow down")
        return "ok"

    result, latency, attempts, errs, error = call_with_retries(fn, 3, [2, 8, 30], sleeps.append)
    assert (result, attempts, error) == ("ok", 3, None)
    assert sleeps == [2, 8] and len(errs) == 2 and latency >= 0


def test_transient_exhausted():
    sleeps = []

    def fn():
        raise TransientAPIError("529: overloaded")

    result, latency, attempts, errs, error = call_with_retries(fn, 3, [2, 8, 30], sleeps.append)
    assert result is None and latency is None
    assert attempts == 4 and sleeps == [2, 8, 30] and error == "api_error:529"


def test_permanent_not_retried():
    def fn():
        raise PermanentAPIError("400: bad request")

    _, _, attempts, _, error = call_with_retries(fn, 3, [2, 8, 30], lambda s: None)
    assert attempts == 1 and error == "api_error:400"


def test_jev_adapter_status_mapping(cfg):
    for status, exc in [(429, TransientAPIError), (529, TransientAPIError), (503, TransientAPIError),
                        (400, PermanentAPIError), (401, PermanentAPIError), (422, PermanentAPIError)]:
        adapter, _ = make_fake_jev_adapter(cfg, transport=lambda req, s=status: httpx.Response(s, text="err"))
        with pytest.raises(exc):
            adapter.decide("ctx", "q", P)


def test_jev_adapter_timeout_is_transient(cfg):
    def boom(req):
        raise httpx.ReadTimeout("timed out", request=req)

    adapter, _ = make_fake_jev_adapter(cfg, transport=boom)
    with pytest.raises(TransientAPIError):
        adapter.decide("ctx", "q", P)


def test_validation_error_is_not_retried(fake_runners, items):
    runners, transport, _ = fake_runners
    n_before = len(transport.bodies)
    runners["jev"].adapter.decide = lambda c, q, ch: jev(choice="refunds")
    meta = {"run_id": "t", "run_name": "smoke", "prompt_version": "v1", "dataset_version": "v1.0"}
    rec = runners["jev"].run_call(items[0], items[0]["options"], "canonical", 0, meta)
    assert rec["error"] == "invalid_label" and rec["attempts"] == 1
    assert len(transport.bodies) == n_before

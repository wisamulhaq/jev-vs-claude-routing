"""Unit tests for the analysis helpers (design doc 7.10)."""
import json

import numpy as np
import pandas as pd
import pytest

from analysis.bootstrap import ci_mean, ci_stat
from analysis.common import item_majorities, majority
from analysis.label_audit import apply_audit, build_sheet
from analysis.metrics_accuracy import macro_f1
from analysis.metrics_calibration import brier, ece
from analysis.score import dedupe, margin_entropy, score
from analysis.simulate_hybrid import simulate
from common.config import DATASET_JSONL
from common.results import ResultWriter


def test_majority_and_tie_break():
    assert majority(["a", "b", "a"]) == "a"
    probs = [{"a": 0.6, "b": 0.4}, {"a": 0.2, "b": 0.8}]
    assert majority(["a", "b"], probs) == "b"
    assert majority(["b", "a"]) == "a"  # no probabilities: alphabetical
    assert majority([None, None]) is None


def test_margin_entropy():
    m, h, top2 = margin_entropy({"a": 0.5, "b": 0.5})
    assert m == 0 and h == pytest.approx(1.0) and set(top2) == {"a", "b"}
    m, h, top2 = margin_entropy({"a": 1.0, "b": 0.0, "c": 0.0, "d": 0.0})
    assert m == 1 and h == 0 and top2[0] == "a"


def test_ece_brier_macro_f1():
    conf = np.array([0.8] * 10)
    correct = np.array([1] * 8 + [0] * 2, dtype=float)
    assert ece(conf, correct) == pytest.approx(0.0)
    assert ece(np.ones(4), np.zeros(4)) == pytest.approx(1.0)
    assert brier([{"a": 1.0, "b": 0.0}, {"a": 0.5, "b": 0.5}], ["a", "a"]).tolist() == [0.0, 0.5]
    gold = np.array(["a", "a", "b", "b"])
    assert macro_f1(gold, gold, ["a", "b"]) == 1.0
    assert macro_f1(gold, np.array(["a", "a", "a", "a"]), ["a", "b"]) == pytest.approx((2 / 3) / 2)


def test_bootstrap():
    v = np.array([0, 1] * 50, dtype=float)
    est, lo, hi = ci_mean(v)
    assert est == 0.5 and lo < 0.5 < hi and ci_mean(v) == (est, lo, hi)
    assert ci_mean(np.ones(20)) == (1.0, 1.0, 1.0)
    assert np.isnan(ci_stat(10, lambda idx: np.nan)[1])


def _raw(item, system, pred, run="A", repeat=0, order="canonical", error=None, probs=None):
    opts = item["options"]
    probs = probs or {o: (1.0 if o == pred else 0.0) for o in opts}
    return {"run_id": "x", "run_name": run, "system": system, "model_version": "m", "item_id": item["id"],
            "test": item["test"], "variant": item["variant"], "repeat_idx": repeat, "order_id": order,
            "options_presented": opts, "predicted_label": pred, "probabilities": probs if pred else None,
            "confidence": 1.0 if pred else None, "flags": [], "input_tokens": 10, "output_tokens": 1,
            "cost_usd": 0.001, "latency_ms": 5.0, "attempts": 1, "error": error}


def test_dedupe_prefers_success(items):
    it = items[0]
    failed = _raw(it, "jev", None, error="api_error:529")
    ok = _raw(it, "jev", it["gold_label"])
    assert dedupe([failed, ok]) == [ok]
    assert dedupe([ok, failed]) == [ok]


def _scored(tmp_path, items, rows):
    path = tmp_path / "raw.jsonl"
    w = ResultWriter(path)
    for r in rows:
        w.write(r)
    return score([path], DATASET_JSONL)


def test_score_fields(tmp_path, items):
    t4 = next(i for i in items if i["test"] == "T4" and i["variant"] == "original" and i["split"] == "test")
    t3 = next(i for i in items if i["test"] == "T3" and i["variant"] == "original" and i["split"] == "test")
    other = next(o for o in t3["options"] if o not in t3["acceptable_labels"])
    df = _scored(tmp_path, items, [_raw(t4, "jev", t4["decoy_label"]), _raw(t3, "jev", t3["acceptable_labels"][1]),
                                   _raw(t3, "claude-opus", other), _raw(t4, "jev", t4["gold_label"], run="smoke")])
    assert len(df) == 3  # smoke rows are not scored
    r4 = df[df["item_id"] == t4["id"]].iloc[0]
    assert (r4["correct"], r4["in_set"], r4["is_decoy"], r4["ok"]) == (False, False, True, False)
    r3 = df[(df["item_id"] == t3["id"]) & (df["system"] == "jev")].iloc[0]
    assert r3["correct"] is None and r3["in_set"] and r3["ok"]
    assert not df[(df["item_id"] == t3["id"]) & (df["system"] == "claude-opus")].iloc[0]["in_set"]


def test_label_audit_sheet_and_apply(tmp_path, items):
    test_items = [i for i in items if i["variant"] == "original" and i["split"] == "test"]
    t2a, t2b = [i for i in test_items if i["test"] == "T2"][:2]
    wrong = next(o for o in t2a["options"] if o != t2a["gold_label"])
    wrong_b = next(o for o in t2b["options"] if o != t2b["gold_label"])
    rows = [_raw(t2a, s, wrong, repeat=r) for s in ("jev", "claude-opus") for r in range(3)]
    rows += [_raw(t2b, "jev", wrong_b, repeat=r) for r in range(3)]
    rows += [_raw(t2b, "claude-opus", t2b["gold_label"], repeat=r) for r in range(3)]
    sheet = build_sheet(_scored(tmp_path, items, rows))
    assert sheet["item_id"].tolist() == [t2a["id"]]  # both agree and both differ from gold
    assert not any("jev" in c or "claude" in c for c in sheet.columns)

    audit = tmp_path / "label_audit.csv"
    pd.DataFrame([{"item_id": t2a["id"], "old_gold_label": t2a["gold_label"], "new_gold_label": wrong,
                   "old_acceptable_labels": "", "new_acceptable_labels": "", "reason": "test"}]).to_csv(audit, index=False)
    out = tmp_path / "v11.jsonl"
    assert apply_audit(audit, out) == 1
    v11 = {json.loads(l)["id"]: json.loads(l) for l in open(out)}
    assert v11[t2a["id"]]["gold_label"] == wrong and v11[t2a["id"]]["acceptable_labels"] == [wrong]
    assert len(v11) == 784

    pd.DataFrame([{"item_id": t2a["id"], "old_gold_label": "", "new_gold_label": "refunds",
                   "old_acceptable_labels": "", "new_acceptable_labels": "", "reason": "x"}]).to_csv(audit, index=False)
    with pytest.raises(SystemExit):
        apply_audit(audit, out)


def test_hybrid_simulation():
    p = pd.DataFrame({"confidence_jev": [1.0, 0.6], "ok_jev": [True, False], "ok_claude": [True, True],
                      "cost_usd_jev": [0.0, 0.0], "cost_usd_claude": [1.0, 1.0],
                      "latency_ms_jev": [1.0, 1.0], "latency_ms_claude": [10.0, 10.0]})
    sim = simulate(p, "x").set_index("tau")
    assert sim.loc[0.5, "accuracy"] == 0.5 and sim.loc[0.5, "escalation_share"] == 0
    assert sim.loc[0.7, "accuracy"] == 1.0 and sim.loc[0.7, "escalation_share"] == 0.5
    assert sim.loc[0.7, "cost_per_1000_usd"] == pytest.approx(500.0)


def test_t3_scored_with_other_tests_uses_in_set(tmp_path, items):
    from fixability.rerun_fix import _ok

    t1 = next(i for i in items if i["test"] == "T1" and i["split"] == "test" and i["variant"] == "original")
    t3 = next(i for i in items if i["test"] == "T3" and i["split"] == "test" and i["variant"] == "original")
    df = _scored(tmp_path, items, [_raw(t1, "jev", t1["gold_label"]), _raw(t3, "jev", t3["acceptable_labels"][0])])
    m = item_majorities(df).set_index("item_id").loc[t3["id"]]
    assert m["maj_correct"] is None and m["maj_in_set"] and _ok(m)


def test_item_majorities_all_agree(tmp_path, items):
    it = next(i for i in items if i["test"] == "T1" and i["split"] == "test" and i["variant"] == "original")
    other = next(o for o in it["options"] if o != it["gold_label"])
    df = _scored(tmp_path, items, [_raw(it, "jev", it["gold_label"], repeat=0), _raw(it, "jev", other, repeat=1),
                                   _raw(it, "jev", it["gold_label"], repeat=2)])
    m = item_majorities(df).iloc[0]
    assert m["majority"] == it["gold_label"] and not m["all_agree"] and m["maj_correct"] and m["k"] == 3

"""7.12 check 8: every written row validates against the 7.8 schema; cost matches pricing.json."""
import json

import pytest

from common.cost import cost_usd
from common.dataset import select_items
from common.results import read_rows, validate_record
from runners.run_experiment import run_experiment


def test_rows_validate(tmp_path, cfg, items, fake_runners, pricing):
    summary = run_experiment("smoke", ["jev", "claude-opus"], "records-test", fake_runners[0], cfg=cfg,
                             items=items, results_dir=tmp_path, log=lambda *a: None)
    rows = read_rows(tmp_path / "raw" / "records-test.jsonl")
    assert len(rows) == 240 and summary["missing_keys"] == 0
    for r in rows:
        assert validate_record(r) == [], (r["system"], r["item_id"], validate_record(r))
        assert r["error"] is None
        assert r["cost_usd"] == pytest.approx(cost_usd(r["system"], r["input_tokens"], r["output_tokens"], pricing))
        assert r["probability_source"] == {"jev": "model", "claude-opus": "verbalized"}[r["system"]]
        assert r["reason"] is None if r["system"] == "jev" else isinstance(r["reason"], str)
    manifest = json.loads((tmp_path / "manifests" / "records-test.json").read_text())
    for key in ("dataset_sha256", "prompt_hashes", "pricing", "systems_yaml", "git_commit", "machine",
                "region", "started_at", "ended_at", "per_system", "model_versions_seen"):
        assert key in manifest
    assert manifest["per_system"]["jev"]["rows"] == 120
    assert manifest["model_versions_seen"] == {"jev": ["jev-1.14.0"], "claude-opus": ["claude-opus-4-7"]}


def test_no_api_key_in_rows_or_manifest(tmp_path, cfg, items, fake_runners):
    run_experiment("smoke", ["jev"], "key-test", fake_runners[0], cfg=cfg, items=select_items(items, "smoke")[:5],
                   results_dir=tmp_path, log=lambda *a: None)
    blob = (tmp_path / "raw" / "key-test.jsonl").read_text() + (tmp_path / "manifests" / "key-test.json").read_text()
    assert "test-key-not-real" not in blob


def test_cost_known_token_counts(pricing):
    assert cost_usd("claude-opus", 1_000_000, 0, pricing) == pytest.approx(5.00)
    assert cost_usd("claude-opus", 0, 1_000_000, pricing) == pytest.approx(25.00)
    assert cost_usd("claude-opus", 1100, 100, pricing) == pytest.approx(0.008)
    assert cost_usd("jev", 1_000_000, 1_000_000, pricing) == pytest.approx(0.042)
    assert cost_usd("jev", 650, 30, pricing) == pytest.approx(0.0000273)


def test_validator_rejects_bad_rows(tmp_path, cfg, items, fake_runners):
    run_experiment("smoke", ["jev"], "bad-test", fake_runners[0], cfg=cfg, items=select_items(items, "smoke")[:5],
                   results_dir=tmp_path, log=lambda *a: None)
    good = read_rows(tmp_path / "raw" / "bad-test.jsonl")[0]
    assert validate_record({**good, "predicted_label": "refunds"})
    assert validate_record({**good, "predicted_label": None})  # null label needs an error
    assert validate_record({**good, "probability_source": "verbalized"})
    assert validate_record({k: v for k, v in good.items() if k != "latency_ms"})
    assert validate_record({**good, "extra": 1})

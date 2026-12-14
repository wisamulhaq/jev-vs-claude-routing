"""7.12 check 9: one real call per system on one dev item writes a valid row. Run with --live."""
import json

import pytest
from dotenv import load_dotenv

from common.config import RESULTS_DIR, ROOT, load_pricing
from common.dataset import select_items
from common.results import ResultWriter, validate_record
from runners.run_claude import ClaudeRunner
from runners.run_jev import JevRunner

LIVE_FILE = RESULTS_DIR / "raw" / "live_check.jsonl"


@pytest.mark.live
@pytest.mark.parametrize("system", ["jev", "claude-opus"])
def test_live_call(system, cfg, templates, items):
    load_dotenv(ROOT / ".env")
    runner_cls = {"jev": JevRunner, "claude-opus": ClaudeRunner}[system]
    runner = runner_cls(cfg, templates, load_pricing())
    item = select_items(items, "smoke")[0]
    meta = {"run_id": "live-check", "run_name": "smoke",
            "prompt_version": cfg["prompt_version"], "dataset_version": cfg["dataset_version"]}
    rec = runner.run_call(item, item["options"], "canonical", 0, meta)
    ResultWriter(LIVE_FILE).write(rec)
    print(json.dumps({k: rec[k] for k in ("system", "model_version", "predicted_label", "probabilities",
                                          "input_tokens", "output_tokens", "cost_usd", "latency_ms",
                                          "attempts", "error", "flags")}, indent=2))
    assert rec["error"] is None, rec["error"]
    assert validate_record(rec) == []

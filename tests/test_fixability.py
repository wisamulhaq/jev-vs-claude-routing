"""Tests for fixability/rerun_fix.py (design doc 7.11); no API calls."""
import csv
import json
import shutil

import pytest

from common.config import ROOT, load_pricing
from common.dataset import select_items
from common.results import ResultWriter, read_rows
from fixability.rerun_fix import chars_changed, load_fix_templates, main
from runners.run_jev import JevRunner
from tests.conftest import make_fake_jev_adapter

FIX_SENTENCE = "Extra rule: FIXTEST."


@pytest.fixture
def prompts_dir(tmp_path):
    d = tmp_path / "prompts"
    shutil.copytree(ROOT / "config" / "prompts", d)
    base = (d / "router_instructions_v1.txt").read_text()
    (d / "router_instructions_v1-fix01.txt").write_text(base.rstrip("\n") + "\n" + FIX_SENTENCE + "\n")
    return d


def test_chars_changed():
    assert chars_changed("abc", "abc") == 0
    assert chars_changed("abc", "abXc") == 1
    assert chars_changed("hello world", "hello there world") == 6


def test_fix_templates(cfg, prompts_dir):
    t, files = load_fix_templates("v1-fix01", cfg, prompts_dir)
    assert set(files) == {"instructions"}
    assert t.instructions.endswith(FIX_SENTENCE)
    with pytest.raises(SystemExit):
        load_fix_templates("v1", cfg, prompts_dir)
    with pytest.raises(SystemExit):
        load_fix_templates("v1-fix99", cfg, prompts_dir)


def test_rerun_fix_end_to_end(tmp_path, cfg, items, prompts_dir):
    test_items = select_items(items, "A")
    target = next(i for i in test_items if i["test"] == "T4" and any(p["paraphrase_of"] == i["id"] for p in items))
    good, regress = [i for i in test_items if i["test"] == "T2"][:2]
    others = [i for i in test_items if i["id"] not in {target["id"], good["id"], regress["id"]}]

    def raw(item, label, repeat, run="A", system="jev"):
        return {"run_id": "A-x", "run_name": run, "system": system, "model_version": "jev-1.14.0",
                "prompt_version": "v1", "dataset_version": "v1.0", "item_id": item["id"], "test": item["test"],
                "variant": item["variant"], "repeat_idx": repeat, "order_id": "canonical",
                "options_presented": item["options"], "predicted_label": label,
                "probabilities": {o: float(o == label) for o in item["options"]}, "probability_source": "model",
                "raw_scores": None, "confidence": 1.0, "reason": None, "flags": [], "input_tokens": 1,
                "output_tokens": 0, "cost_usd": 0.0, "latency_ms": 1.0, "attempts": 1, "error": None,
                "raw_response": {}, "timestamp": "t"}

    baseline = tmp_path / "raw" / "A-test.jsonl"
    w = ResultWriter(baseline)
    for r in range(3):
        w.write(raw(target, target["decoy_label"], r))
        for it in [good, regress] + others:
            w.write(raw(it, it["gold_label"] or it["acceptable_labels"][0], r))

    seen_contexts = []

    def answer(body):
        ctx = body["state"]
        seen_contexts.append(ctx)
        item = by_text[ctx.rsplit("Customer message:\n", 1)[1]]
        label = item["acceptable_labels"][0]
        if item["id"] == regress["id"]:
            label = next(o for o in item["options"] if o != label)
        return label

    by_text = {i["text"]: i for i in items}

    class Transport:
        def __call__(self, request):
            import httpx
            body = json.loads(request.content)
            label = answer(body)
            choices = list(body["questions"]["route"]["criteria"])
            return httpx.Response(200, json={
                "model": "jev-1.14.0",
                "answers": {"route": {"type": "choice", "choice": label, "confidence": 1.0,
                                      "probabilities": {c: float(c == label) for c in choices}}},
                "usage": {"input_tokens": 700, "output_tokens": 30}})

    def factory(system, cfg_, templates):
        adapter, _ = make_fake_jev_adapter(cfg_, transport=Transport())
        return JevRunner(cfg_, templates, load_pricing(), adapter=adapter, sleep=lambda s: None)

    log = tmp_path / "fix_log.csv"
    argv = ["--system", "jev", "--prompt-version", "v1-fix01", "--items", target["id"], "--with-paraphrases",
            "--regression-split", "test", "--baseline", str(baseline), "--attempt-no", "1", "--ladder-level", "2",
            "--root-cause", "decoy keyword", "--append-log"]
    rows = main(argv, runner_factory=factory, results_dir=tmp_path, prompts_dir=prompts_dir, fix_log=log)

    assert all(c.endswith(FIX_SENTENCE + "\n\nCustomer message:\n" + c.rsplit("Customer message:\n", 1)[1])
               for c in seen_contexts), "fix prompt was not sent"
    n_para = sum(p["paraphrase_of"] == target["id"] for p in items)
    out = read_rows(tmp_path / "raw" / "fix-jev-v1-fix01.jsonl")
    assert len(out) == 5 * (1 + n_para) + len(test_items) - 1
    assert {r["prompt_version"] for r in out} == {"v1-fix01"} and {r["run_name"] for r in out} == {"fix"}

    row = rows[0]
    assert row["fixed"] == "y"
    assert row["paraphrases_fixed"] == f"{n_para}/{n_para}"
    assert row["regressions"] == "1" and row["regressed_item_ids"] == regress["id"]
    assert row["chars_changed"] == len(FIX_SENTENCE) + 1
    logged = list(csv.DictReader(open(log)))
    assert logged[-1]["item_id"] == target["id"] and logged[-1]["ladder_level"] == "2"

    # Rerunning resumes: nothing new is called.
    seen_contexts.clear()
    main(argv[:-1], runner_factory=factory, results_dir=tmp_path, prompts_dir=prompts_dir, fix_log=log)
    assert seen_contexts == []

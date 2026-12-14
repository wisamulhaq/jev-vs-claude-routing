"""7.12 check 7: killing and restarting a run produces no duplicate keys."""
from collections import Counter

import pytest

from common.results import is_final, read_rows, result_key
from runners.run_experiment import build_tasks, run_experiment
from common.dataset import select_items


class Killer:
    """Wraps a runner and raises KeyboardInterrupt after `limit` calls in total."""

    def __init__(self, runner, state, limit):
        self.runner, self.state, self.limit = runner, state, limit
        self.system = runner.system

    def run_call(self, *a, **kw):
        with self.state["lock"]:
            self.state["n"] += 1
            if self.state["n"] > self.limit:
                raise KeyboardInterrupt
        return self.runner.run_call(*a, **kw)


def test_kill_and_resume(tmp_path, cfg, items, fake_runners):
    import threading

    runners, _, _ = fake_runners
    state = {"n": 0, "lock": threading.Lock()}
    killers = {s: Killer(r, state, limit=57) for s, r in runners.items()}
    with pytest.raises(KeyboardInterrupt):
        run_experiment("smoke", ["jev", "claude-opus"], "resume-test", killers, cfg=cfg, items=items,
                       results_dir=tmp_path, log=lambda *a: None)

    out = tmp_path / "raw" / "resume-test.jsonl"
    partial = read_rows(out)
    assert 0 < len(partial) < 240
    with open(out, "a") as f:
        f.write('{"run_id": "resume-test", "torn')  # a half-written line from the kill

    summary = run_experiment("smoke", ["jev", "claude-opus"], "resume-test", runners, cfg=cfg, items=items,
                             results_dir=tmp_path, log=lambda *a: None)
    rows = read_rows(out)
    keys = Counter(result_key(r) for r in rows if is_final(r))
    assert all(v == 1 for v in keys.values()), "duplicate keys after resume"
    assert len(keys) == 240 and summary["missing_keys"] == 0
    planned = {("smoke", t[4], t[0]["id"], t[1], t[2])
               for t in build_tasks(select_items(items, "smoke"), "smoke", ["jev", "claude-opus"], cfg)}
    assert set(keys) == planned
    manifest = (tmp_path / "manifests" / "resume-test.json").read_text()
    assert '"status": "complete"' in manifest


def test_api_errors_are_rerun_validation_errors_are_not(tmp_path, cfg, items, fake_runners):
    runners, _, _ = fake_runners
    smoke = select_items(items, "smoke")[:3]
    real_jev = runners["jev"].run_call

    def first_pass(item, presented, order_id, r, meta):
        rec = real_jev(item, presented, order_id, r, meta)
        if item["id"] == smoke[0]["id"]:
            rec.update(error="api_error:529", predicted_label=None, probabilities=None)
        if item["id"] == smoke[1]["id"]:
            rec.update(error="invalid_label", predicted_label=None)
        return rec

    runners["jev"].run_call = first_pass
    run_experiment("smoke", ["jev"], "rerun-test", runners, cfg=cfg, items=smoke,
                   results_dir=tmp_path, log=lambda *a: None)
    seen = []
    runners["jev"].run_call = lambda item, *a: seen.append(item["id"]) or real_jev(item, *a)
    run_experiment("smoke", ["jev"], "rerun-test", runners, cfg=cfg, items=smoke,
                   results_dir=tmp_path, log=lambda *a: None)
    assert seen == [smoke[0]["id"]]

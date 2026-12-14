"""7.12 check 1: dataset hash, size, unique ids and counts (design doc section 1)."""
from collections import Counter

import pytest

from common.config import DATASET_JSONL
from common.dataset import DatasetHashError, check_hash, select_items


def test_hash_matches_systems_yaml(cfg):
    assert check_hash(DATASET_JSONL, cfg["dataset_sha256_prefix"]).startswith("0d0161c7fa6a172a")


def test_hash_mismatch_stops(tmp_path, cfg):
    bad = tmp_path / "d.jsonl"
    bad.write_bytes(DATASET_JSONL.read_bytes() + b"\n")
    with pytest.raises(DatasetHashError):
        check_hash(bad, cfg["dataset_sha256_prefix"])


def test_rows_and_unique_ids(items):
    assert len(items) == 784
    assert len({i["id"] for i in items}) == 784


def test_original_counts_per_test_and_split(items):
    orig = [i for i in items if i["variant"] == "original"]
    assert len(orig) == 620
    c = Counter((i["test"], i["split"]) for i in orig)
    assert c == {
        ("T1", "dev"): 30, ("T1", "test"): 120,
        ("T2", "dev"): 30, ("T2", "test"): 120,
        ("T3", "dev"): 30, ("T3", "test"): 120,
        ("T4", "dev"): 30, ("T4", "test"): 140,
    }


def test_paraphrases(items):
    para = [i for i in items if i["variant"] != "original"]
    assert len(para) == 164
    assert all(i["split"] == "test" for i in para)
    assert Counter(i["test"] for i in para) == {"T1": 40, "T2": 40, "T3": 40, "T4": 44}
    ids = {i["id"] for i in items}
    assert all(i["paraphrase_of"] in ids for i in para)


def test_options_and_labels(items):
    for i in items:
        if i["test"] == "T1":
            assert i["options"] == ["billing", "technical"]
        else:
            assert len(i["options"]) == 4
        if i["test"] == "T3":
            assert i["gold_label"] is None and len(i["acceptable_labels"]) == 2
        else:
            assert i["acceptable_labels"] == [i["gold_label"]]
        assert set(i["acceptable_labels"]) <= set(i["options"])


def test_run_selection(items):
    assert len(select_items(items, "smoke")) == 120
    assert len(select_items(items, "A")) == 500
    assert len(select_items(items, "C")) == 500
    assert len(select_items(items, "B")) == 164

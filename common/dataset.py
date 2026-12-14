"""Dataset loading, hash check and run selection (design doc 7.4)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from common.config import DATASET_JSONL, load_systems

# Fields that may be sent to a model. Everything else is for scoring only.
MODEL_VISIBLE_FIELDS = ("text", "options")
SCORING_ONLY_FIELDS = (
    "gold_label", "acceptable_labels", "decoy_label", "case_type",
    "rationale", "test", "split", "legacy_id",
)
RUN_NAMES = ("smoke", "A", "B", "C")


class DatasetHashError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def check_hash(path: Path = DATASET_JSONL, expected_prefix: str | None = None) -> str:
    if expected_prefix is None:
        expected_prefix = load_systems()["dataset_sha256_prefix"]
    digest = sha256_file(path)
    if not digest.startswith(expected_prefix):
        raise DatasetHashError(
            f"{path} sha256 {digest[:16]}… does not match expected prefix {expected_prefix}"
        )
    return digest


def load_dataset(path: Path = DATASET_JSONL, check: bool = True) -> list[dict]:
    if check:
        check_hash(path)
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def select_items(items: list[dict], run_name: str) -> list[dict]:
    if run_name == "smoke":
        return [i for i in items if i["split"] == "dev" and i["variant"] == "original"]
    if run_name in ("A", "C"):
        return [i for i in items if i["split"] == "test" and i["variant"] == "original"]
    if run_name == "B":
        return [i for i in items if i["variant"] != "original"]
    raise ValueError(f"unknown run {run_name!r}; expected one of {RUN_NAMES}")


def model_view(item: dict) -> dict:
    """The only part of an item a runner may pass to a model."""
    return {k: item[k] for k in MODEL_VISIBLE_FIELDS}

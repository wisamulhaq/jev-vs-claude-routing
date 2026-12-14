"""Result records (design doc 7.8): schema, validation, append-only writer, resume keys."""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

NUM = (int, float)
OPT_STR = (str, type(None))
OPT_NUM = (int, float, type(None))
OPT_DICT = (dict, type(None))

SCHEMA: dict[str, tuple] = {
    "run_id": (str,),
    "run_name": (str,),
    "system": (str,),
    "model_version": OPT_STR,
    "prompt_version": (str,),
    "dataset_version": (str,),
    "item_id": (str,),
    "test": (str,),
    "variant": (str,),
    "repeat_idx": (int,),
    "order_id": (str,),
    "options_presented": (list,),
    "predicted_label": OPT_STR,
    "probabilities": OPT_DICT,
    "probability_source": (str,),
    "raw_scores": OPT_DICT,
    "confidence": OPT_NUM,
    "reason": OPT_STR,
    "flags": (list,),
    "input_tokens": (int, type(None)),
    "output_tokens": (int, type(None)),
    "cost_usd": NUM,
    "latency_ms": OPT_NUM,
    "attempts": (int,),
    "error": OPT_STR,
    "raw_response": OPT_DICT,
    "timestamp": (str,),
}
RUN_NAMES = {"smoke", "A", "B", "C", "fix"}
SYSTEMS = {"jev", "claude-opus"}
PROBABILITY_SOURCES = {"jev": "model", "claude-opus": "verbalized"}
# Validation errors come from a successful API call; they are final and never retried.
VALIDATION_ERRORS = {"invalid_label", "invalid_scores", "invalid_probabilities", "no_tool_use"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def result_key(rec: dict) -> tuple:
    return (rec["run_name"], rec["system"], rec["item_id"], rec["repeat_idx"], rec["order_id"])


def is_final(rec: dict) -> bool:
    return rec.get("error") is None or rec.get("error") in VALIDATION_ERRORS


def validate_record(rec: dict) -> list[str]:
    errs = []
    missing = set(SCHEMA) - set(rec)
    extra = set(rec) - set(SCHEMA)
    if missing:
        errs.append(f"missing fields: {sorted(missing)}")
    if extra:
        errs.append(f"unexpected fields: {sorted(extra)}")
    for k, types in SCHEMA.items():
        if k in rec and (not isinstance(rec[k], types) or (isinstance(rec[k], bool) and bool not in types)):
            errs.append(f"{k}: bad type {type(rec[k]).__name__}")
    if errs:
        return errs
    if rec["run_name"] not in RUN_NAMES:
        errs.append(f"run_name {rec['run_name']!r}")
    if rec["system"] not in SYSTEMS:
        errs.append(f"system {rec['system']!r}")
    if rec["probability_source"] != PROBABILITY_SOURCES.get(rec["system"]):
        errs.append("probability_source does not match system")
    opts = rec["options_presented"]
    if rec["predicted_label"] is None:
        if rec["error"] is None:
            errs.append("predicted_label is null but error is not set")
    elif rec["predicted_label"] not in opts:
        errs.append("predicted_label not in options_presented")
    if rec["probabilities"] is not None:
        if list(rec["probabilities"]) != opts:
            errs.append("probabilities keys differ from options_presented")
        elif abs(sum(rec["probabilities"].values()) - 1) > 1e-6:
            errs.append("probabilities do not sum to 1")
    if rec["error"] is None:
        for k in ("model_version", "probabilities", "confidence", "latency_ms"):
            if rec[k] is None:
                errs.append(f"{k} is null on a successful row")
    if rec["attempts"] < 1:
        errs.append("attempts < 1")
    return errs


class ResultWriter:
    """Thread-safe append-only JSONL writer; each row is flushed and fsynced."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        # A killed process can leave a torn last line; end it so the next row starts cleanly.
        if self.path.exists() and self.path.stat().st_size > 0:
            with open(self.path, "rb+") as f:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    f.write(b"\n")

    def write(self, rec: dict) -> None:
        line = json.dumps(rec, ensure_ascii=False)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())


def read_rows(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a torn final line from a killed process
    return rows


def done_keys(path: Path) -> set[tuple]:
    return {result_key(r) for r in read_rows(path) if is_final(r)}

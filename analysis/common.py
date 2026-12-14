"""Shared helpers for the analysis scripts: paths, loading the scored table, majority votes."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from common.config import RESULTS_DIR, ROOT

SCORED_DIR = RESULTS_DIR / "scored"
SCORED_FILE = SCORED_DIR / "scored.jsonl"
TABLES_DIR = ROOT / "reports" / "tables"
FIGURES_DIR = ROOT / "reports" / "figures"
SYSTEMS = ["jev", "claude-opus"]
TESTS = ["T1", "T2", "T3", "T4"]


def load_scored(path: Path = SCORED_FILE) -> pd.DataFrame:
    if not Path(path).exists():
        raise SystemExit(f"{path} not found; run `python -m analysis.score` first")
    return pd.read_json(path, lines=True, dtype=False)


def ok_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["predicted_label"].notna()]


def majority(labels: list, probs: list | None = None) -> str | None:
    """Most frequent label; ties go to the tied label with the highest mean probability, then alphabetically."""
    labels = [l for l in labels if l is not None]
    if not labels:
        return None
    counts = Counter(labels)
    top = max(counts.values())
    tied = sorted(l for l, c in counts.items() if c == top)
    if len(tied) == 1 or not probs:
        return tied[0]
    mean_p = {l: sum((p or {}).get(l, 0.0) for p in probs) / len(probs) for l in tied}
    return max(tied, key=lambda l: (mean_p[l], -tied.index(l)))


def item_majorities(calls: pd.DataFrame) -> pd.DataFrame:
    """One row per (system, item_id, order_id) with the majority decision and item metadata."""
    rows = []
    for (system, item_id, order_id), g in calls.groupby(["system", "item_id", "order_id"], sort=False):
        first = g.iloc[0]
        maj = majority(list(g["predicted_label"]), list(g["probabilities"]))
        acc = first["acceptable_labels"]
        rows.append({
            "system": system, "item_id": item_id, "order_id": order_id,
            "test": first["test"], "variant": first["variant"], "group_id": first["group_id"],
            "case_type": first["case_type"], "gold_label": first["gold_label"],
            "acceptable_labels": acc, "decoy_label": first["decoy_label"],
            "majority": maj, "k": len(g),
            "all_agree": g["predicted_label"].nunique(dropna=False) == 1,
            "maj_correct": (maj == first["gold_label"]) if pd.notna(first["gold_label"]) else None,
            "maj_in_set": maj in acc,
        })
    return pd.DataFrame(rows)


def write_table(df: pd.DataFrame, name: str) -> Path:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLES_DIR / name
    df.to_csv(path, index=False)
    return path


def write_json(obj, name: str) -> Path:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLES_DIR / name
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return path

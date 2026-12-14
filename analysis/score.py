"""Join every call to its item and score it (design doc 7.10).

python -m analysis.score                       # all A/B/C raw files, dataset v1.0
python -m analysis.score --dataset results/datasets/routing_dataset_v1.1.jsonl --out results/scored/scored_v1.1.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from analysis.common import SCORED_FILE
from common.config import DATASET_JSONL, RESULTS_DIR
from common.dataset import load_dataset
from common.results import read_rows, result_key

SCORED_RUNS = {"A", "B", "C"}
CALL_FIELDS = [
    "run_id", "run_name", "system", "model_version", "item_id", "test", "variant", "repeat_idx", "order_id",
    "options_presented", "predicted_label", "probabilities", "confidence", "flags", "input_tokens",
    "output_tokens", "cost_usd", "latency_ms", "attempts", "error",
]
ITEM_FIELDS = ["split", "paraphrase_of", "gold_label", "acceptable_labels", "decoy_label", "case_type", "source", "text"]


def margin_entropy(probs: dict | None) -> tuple[float | None, float | None, list | None]:
    if not probs:
        return None, None, None
    ranked = sorted(probs.items(), key=lambda kv: -kv[1])
    margin = ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else 0.0)
    entropy = -sum(p * math.log2(p) for _, p in ranked if p > 0)
    return margin, entropy, [ranked[0][0], ranked[1][0]] if len(ranked) > 1 else None


def dedupe(rows: list[dict]) -> list[dict]:
    """Keep one row per key, preferring a successful one (failed attempts can precede a resumed success)."""
    best: dict[tuple, dict] = {}
    for r in rows:
        k = result_key(r)
        if k not in best or (best[k]["error"] is not None and r["error"] is None):
            best[k] = r
    return list(best.values())


def score(raw_files: list[Path], dataset_path: Path, runs: set[str] = SCORED_RUNS) -> pd.DataFrame:
    items = {i["id"]: i for i in load_dataset(dataset_path, check=(dataset_path == DATASET_JSONL))}
    rows = [r for f in raw_files for r in read_rows(f) if r.get("run_name") in runs]
    out = []
    for r in dedupe(rows):
        item = items[r["item_id"]]
        rec = {k: r[k] for k in CALL_FIELDS}
        rec.update({k: item[k] for k in ITEM_FIELDS})
        rec["group_id"] = item["paraphrase_of"] or item["id"]
        pred, gold = r["predicted_label"], item["gold_label"]
        rec["correct"] = (pred == gold) if (gold is not None and pred is not None) else None
        rec["in_set"] = (pred in item["acceptable_labels"]) if pred is not None else None
        rec["is_decoy"] = (pred == item["decoy_label"]) if (item["decoy_label"] and pred is not None) else None
        rec["ok"] = rec["correct"] if gold is not None else rec["in_set"]
        rec["margin"], rec["entropy"], rec["top2"] = margin_entropy(r["probabilities"])
        n = len(r["options_presented"])
        rec["entropy_norm"] = rec["entropy"] / math.log2(n) if rec["entropy"] is not None else None
        rec["dataset_version"] = dataset_path.name
        out.append(rec)
    return pd.DataFrame(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", nargs="*", type=Path, help="raw JSONL files (default: every file in results/raw)")
    p.add_argument("--dataset", type=Path, default=DATASET_JSONL)
    p.add_argument("--out", type=Path, default=SCORED_FILE)
    args = p.parse_args(argv)

    raw = args.raw or sorted((RESULTS_DIR / "raw").glob("*.jsonl"))
    df = score(raw, args.dataset)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for rec in df.to_dict(orient="records"):
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    print(f"scored {len(df)} calls from {len(raw)} files -> {args.out}")
    print(df.groupby(["run_name", "system"]).size().unstack(fill_value=0).to_string())
    print(f"calls with no decision: {int(df['predicted_label'].isna().sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

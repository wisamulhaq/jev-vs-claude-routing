"""Latency percentiles, cost per 1,000 decisions, cost per correct decision, error rates (design doc 5.5).

Cost per correct decision = cost of one decision per item (mean cost per call x items)
divided by the number of correct majority decisions, so the k repeats don't inflate it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.common import SYSTEMS, TESTS, item_majorities, load_scored, ok_rows, write_table
from analysis.metrics_accuracy import run_a


def latency(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    ok = df[df["latency_ms"].notna()]
    for system in SYSTEMS:
        for test in TESTS + ["ALL"]:
            s = ok[(ok["system"] == system) & ((ok["test"] == test) if test != "ALL" else True)]
            lat = s["latency_ms"].to_numpy(float)
            rows.append({"system": system, "test": test, "calls": len(lat),
                         "p50_ms": np.percentile(lat, 50), "p95_ms": np.percentile(lat, 95),
                         "p99_ms": np.percentile(lat, 99), "mean_ms": lat.mean()})
    return pd.DataFrame(rows)


def cost(df: pd.DataFrame) -> pd.DataFrame:
    a = run_a(df)
    maj = item_majorities(ok_rows(a))
    rows = []
    for system in SYSTEMS:
        for test in TESTS + ["ALL"]:
            calls = a[(a["system"] == system) & ((a["test"] == test) if test != "ALL" else True)]
            m = maj[(maj["system"] == system) & ((maj["test"] == test) if test != "ALL" else True)]
            per_call = calls["cost_usd"].mean()
            n_items = calls["item_id"].nunique()
            # T3 has no single gold label; a correct decision there is an in-set one.
            n_correct = int(np.where(m["test"] == "T3", m["maj_in_set"], m["maj_correct"].fillna(False)).sum())
            rows.append({"system": system, "test": test, "items": n_items,
                         "mean_input_tokens": calls["input_tokens"].mean(),
                         "mean_output_tokens": calls["output_tokens"].mean(),
                         "cost_per_call_usd": per_call, "cost_per_1000_usd": 1000 * per_call,
                         "correct_majority_decisions": n_correct,
                         "cost_per_correct_usd": per_call * n_items / n_correct if n_correct else np.nan})
    return pd.DataFrame(rows)


def errors(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (run, system), g in df.groupby(["run_name", "system"]):
        rows.append({"run": run, "system": system, "calls": len(g),
                     "error_rate": g["error"].notna().mean(),
                     "retried_calls": int((g["attempts"] > 1).sum()),
                     "total_cost_usd": g["cost_usd"].sum()})
    return pd.DataFrame(rows)


def main() -> int:
    df = load_scored()
    lat, cst, err = latency(df), cost(df), errors(df)
    write_table(lat, "latency.csv")
    write_table(cst, "cost.csv")
    write_table(err, "errors.csv")
    pd.set_option("display.width", 200)
    print("Latency (ms, all scored calls):\n" + lat[lat["test"] == "ALL"].round(0).to_string(index=False))
    print("\nCost (run A):\n" + cst[["system", "test", "cost_per_1000_usd", "cost_per_correct_usd"]]
          .round(5).to_string(index=False))
    print("\nErrors and spend by run:\n" + err.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

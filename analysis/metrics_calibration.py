"""Calibration: ECE, Brier, reliability bins, confidence histograms, Claude score-quality flags (design doc 5.4).

Confidence = probability of the chosen route (Jev: model probability; Claude: verbalised score).
Uses run A on T1 + T2 + T4.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.bootstrap import ci_stat
from analysis.common import SYSTEMS, load_scored, write_table
from analysis.metrics_accuracy import ACC_TESTS, run_a

N_BINS = 10


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = N_BINS) -> float:
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            total += mask.sum() * abs(correct[mask].mean() - conf[mask].mean())
    return total / len(conf)


def brier(probs: list[dict], gold: list[str]) -> np.ndarray:
    return np.array([sum((p - (k == g)) ** 2 for k, p in pr.items()) for pr, g in zip(probs, gold)])


def main() -> int:
    df = load_scored()
    a = run_a(df)
    a = a[a["test"].isin(ACC_TESTS) & a["confidence"].notna()]

    summary, bins_rows, hist_rows = [], [], []
    for system in SYSTEMS:
        s = a[a["system"] == system].reset_index(drop=True)
        conf = s["confidence"].to_numpy(float)
        correct = s["correct"].astype(float).to_numpy()
        br = brier(s["probabilities"].tolist(), s["gold_label"].tolist())
        item_idx = {iid: np.flatnonzero(s["item_id"].to_numpy() == iid) for iid in s["item_id"].unique()}
        groups = list(item_idx.values())

        def resampled(idx):
            return np.concatenate([groups[i] for i in idx])

        e = ci_stat(len(groups), lambda idx: ece(conf[resampled(idx)], correct[resampled(idx)]), n=2000)
        b = ci_stat(len(groups), lambda idx: br[resampled(idx)].mean(), n=2000)
        summary.append({"system": system, "calls": len(s), "ece": e[0], "ece_lo": e[1], "ece_hi": e[2],
                        "brier": b[0], "brier_lo": b[1], "brier_hi": b[2],
                        "mean_confidence": conf.mean(), "accuracy": correct.mean(),
                        "share_conf_eq_1": float(np.mean(conf >= 0.9999)),
                        "distinct_conf_values": int(len(np.unique(np.round(conf, 4))))})

        idx = np.minimum((conf * N_BINS).astype(int), N_BINS - 1)
        for bn in range(N_BINS):
            mask = idx == bn
            bins_rows.append({"system": system, "bin_lo": bn / N_BINS, "bin_hi": (bn + 1) / N_BINS,
                              "calls": int(mask.sum()),
                              "mean_confidence": conf[mask].mean() if mask.any() else np.nan,
                              "accuracy": correct[mask].mean() if mask.any() else np.nan})
        counts, edges = np.histogram(conf, bins=np.linspace(0, 1, 101))
        hist_rows += [{"system": system, "conf_lo": edges[i], "conf_hi": edges[i + 1], "calls": int(c)}
                      for i, c in enumerate(counts)]

    claude_all = df[df["system"] == "claude-opus"]
    flags = {f: float(claude_all["flags"].apply(lambda x: f in (x or [])).mean())
             for f in ["route_score_mismatch", "scores_renormalised", "thinking_present", "max_tokens"]}
    flags_df = pd.DataFrame([{"system": "claude-opus", "calls": len(claude_all), **flags}])

    summary = pd.DataFrame(summary)
    write_table(summary, "calibration.csv")
    write_table(pd.DataFrame(bins_rows), "reliability_bins.csv")
    write_table(pd.DataFrame(hist_rows), "confidence_histogram.csv")
    write_table(flags_df, "claude_score_flags.csv")

    pd.set_option("display.width", 200)
    print(summary.round(4).to_string(index=False))
    print("\nTop confidence values:")
    for system in SYSTEMS:
        vc = a[a["system"] == system]["confidence"].round(2).value_counts(normalize=True).head(6)
        print(f"  {system}: " + ", ".join(f"{k:.2f}: {100*v:.0f}%" for k, v in vc.items()))
    print("\nClaude score-quality flag rates (all runs):\n" + flags_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""T3 ambiguity: in-set rate, flip rate, side bias, margin and entropy vs T1/T2 (design doc 5.2). Run A, canonical."""
from __future__ import annotations

import pandas as pd

from analysis.bootstrap import ci_mean
from analysis.common import SYSTEMS, item_majorities, load_scored, ok_rows, write_table
from analysis.metrics_accuracy import run_a


def main() -> int:
    a = run_a(load_scored())
    t3 = a[a["test"] == "T3"]
    maj = item_majorities(ok_rows(t3))

    summary = []
    for system in SYSTEMS:
        calls = t3[t3["system"] == system]
        m = maj[maj["system"] == system]
        per_item_in_set = calls.groupby("item_id")["in_set"].apply(lambda s: s.fillna(False).astype(float).mean())
        top2_is_pair = calls.apply(
            lambda r: r["top2"] is not None and set(r["top2"]) == set(r["acceptable_labels"]), axis=1)
        per_item_top2 = top2_is_pair.groupby(calls["item_id"]).mean()
        row = {"system": system, "items": len(m), "calls": len(calls)}
        for name, values in [("in_set_rate", per_item_in_set), ("majority_in_set", m["maj_in_set"].astype(float)),
                             ("flip_rate", (~m["all_agree"]).astype(float)), ("top2_is_acceptable_pair", per_item_top2)]:
            est, lo, hi = ci_mean(values.to_numpy())
            row.update({name: est, f"{name}_lo": lo, f"{name}_hi": hi})
        summary.append(row)
    summary = pd.DataFrame(summary)

    side = []
    for system in SYSTEMS:
        calls = t3[(t3["system"] == system) & (t3["in_set"] == True)]  # noqa: E712
        pair = calls["acceptable_labels"].apply(lambda x: " vs ".join(sorted(x)))
        for p, g in calls.groupby(pair):
            first, second = p.split(" vs ")
            side.append({"system": system, "pair": p, "in_set_calls": len(g),
                         f"share_first": (g["predicted_label"] == first).mean(), "first": first, "second": second})
    side = pd.DataFrame(side)

    unc = []
    for system in SYSTEMS:
        for test in ["T1", "T2", "T3"]:
            calls = a[(a["system"] == system) & (a["test"] == test) & a["margin"].notna()]
            row = {"system": system, "test": test, "calls": len(calls)}
            for col in ["margin", "entropy", "entropy_norm"]:
                per_item = calls.groupby("item_id")[col].mean()
                est, lo, hi = ci_mean(per_item.to_numpy())
                row.update({f"mean_{col}": est, f"mean_{col}_lo": lo, f"mean_{col}_hi": hi})
            unc.append(row)
    unc = pd.DataFrame(unc)

    write_table(summary, "t3_summary.csv")
    write_table(side, "t3_side_bias.csv")
    write_table(unc, "uncertainty_by_test.csv")

    pd.set_option("display.width", 200)
    print(summary[["system", "in_set_rate", "majority_in_set", "flip_rate", "top2_is_acceptable_pair"]]
          .round(3).to_string(index=False))
    print("\nSide bias (share of in-set calls going to the first route of each pair):")
    print(side.pivot(index="pair", columns="system", values="share_first").round(2).to_string())
    print("\nMean margin / normalised entropy by test (lower margin on T3 = ambiguity-aware):")
    print(unc[["system", "test", "mean_margin", "mean_entropy_norm"]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

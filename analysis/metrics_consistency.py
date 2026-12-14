"""Consistency: run-to-run, paraphrase groups, option order, position bias (design doc 5.3)."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from statsmodels.stats.inter_rater import fleiss_kappa

from analysis.bootstrap import ci_mean
from analysis.common import SYSTEMS, TESTS, item_majorities, load_scored, ok_rows, write_table


def run_to_run(a: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for system in SYSTEMS:
        for test in TESTS + ["ALL"]:
            calls = a[(a["system"] == system) & ((a["test"] == test) if test != "ALL" else True)]
            groups = [g["predicted_label"].fillna("none").tolist() for _, g in calls.groupby("item_id")]
            groups = [g for g in groups if len(g) > 1]
            if not groups:
                continue
            all_agree = np.array([len(set(g)) == 1 for g in groups], dtype=float)
            pairwise = np.array([np.mean([x == y for x, y in combinations(g, 2)]) for g in groups])
            cats = sorted({l for g in groups for l in g})
            k = min(len(g) for g in groups)
            table = np.array([[g[:k].count(c) for c in cats] for g in groups])
            kappa = fleiss_kappa(table) if len(cats) > 1 else np.nan
            est, lo, hi = ci_mean(all_agree)
            rows.append({"system": system, "test": test, "items": len(groups), "k": k,
                         "all_agree": est, "all_agree_lo": lo, "all_agree_hi": hi,
                         "mean_pairwise_agreement": pairwise.mean(), "fleiss_kappa": kappa})
    return pd.DataFrame(rows)


def paraphrase(df: pd.DataFrame) -> pd.DataFrame:
    calls = df[(df["order_id"] == "canonical") & (df["run_name"].isin(["A", "B"]))]
    group_ids = set(calls.loc[calls["variant"] != "original", "group_id"])
    calls = calls[calls["group_id"].isin(group_ids)]
    maj = item_majorities(ok_rows(calls))
    rows = []
    for system in SYSTEMS:
        m = maj[maj["system"] == system]
        for test in TESTS + ["ALL"]:
            mt = m if test == "ALL" else m[m["test"] == test]
            per_group = mt.groupby("group_id").agg(n=("majority", "size"), distinct=("majority", "nunique"))
            per_group = per_group[per_group["n"] == 3]
            est, lo, hi = ci_mean((per_group["distinct"] == 1).astype(float).to_numpy())
            rows.append({"system": system, "test": test, "groups": len(per_group),
                         "group_agreement": est, "group_agreement_lo": lo, "group_agreement_hi": hi})
    return pd.DataFrame(rows)


def option_order(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Run C has k=1 per order, so compare with run A's first canonical repeat for a like-for-like single call.
    canon = df[(df["run_name"] == "A") & (df["repeat_idx"] == 0) & (df["split"] == "test")]
    extra = df[df["run_name"] == "C"]
    both = pd.concat([canon, extra])
    rows = []
    for system in SYSTEMS:
        s = both[both["system"] == system]
        for test in TESTS + ["ALL"]:
            st = s if test == "ALL" else s[s["test"] == test]
            per_item = st.groupby("item_id").agg(n=("order_id", "nunique"),
                                                 distinct=("predicted_label", lambda x: x.fillna("none").nunique()))
            per_item = per_item[per_item["n"] > 1]
            est, lo, hi = ci_mean((per_item["distinct"] == 1).astype(float).to_numpy())
            rows.append({"system": system, "test": test, "items": len(per_item),
                         "order_invariant": est, "order_invariant_lo": lo, "order_invariant_hi": hi})
    inv = pd.DataFrame(rows)

    pos = []
    ok = both[both["predicted_label"].notna()]
    for system in SYSTEMS:
        for n_opts in (2, 4):
            s = ok[(ok["system"] == system) & (ok["options_presented"].apply(len) == n_opts)]
            picked = s.apply(lambda r: r["options_presented"].index(r["predicted_label"]), axis=1)
            g = s[s["gold_label"].notna()]
            gold_pos = g.apply(lambda r: r["options_presented"].index(r["gold_label"]), axis=1)
            for p in range(n_opts):
                pos.append({"system": system, "n_options": n_opts, "position": p + 1, "calls": len(s),
                            "picked_share": (picked == p).mean(),
                            "gold_share": (gold_pos == p).mean() if len(g) else np.nan})
    return inv, pd.DataFrame(pos)


def main() -> int:
    df = load_scored()
    a = df[(df["run_name"] == "A") & (df["order_id"] == "canonical") & (df["split"] == "test")]
    r2r = run_to_run(a)
    para = paraphrase(df)
    inv, pos = option_order(df)
    write_table(r2r, "consistency_run_to_run.csv")
    write_table(para, "consistency_paraphrase.csv")
    write_table(inv, "consistency_option_order.csv")
    write_table(pos, "position_bias.csv")

    pd.set_option("display.width", 200)
    print("Run-to-run (share of items where all k calls agree):")
    print(r2r[["system", "test", "k", "all_agree", "mean_pairwise_agreement", "fleiss_kappa"]].round(3).to_string(index=False))
    print("\nParaphrase groups with the same majority decision for all 3 texts:")
    print(para.pivot(index="test", columns="system", values="group_agreement").round(3).to_string())
    print("\nOption-order invariance (single call per order):")
    print(inv.pivot(index="test", columns="system", values="order_invariant").round(3).to_string())
    print("\nPosition bias (picked vs gold share by presented position):")
    print(pos.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

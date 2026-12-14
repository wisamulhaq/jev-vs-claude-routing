"""Accuracy, macro-F1, confusion matrices, McNemar, T4 decoy capture and injection obedience (design doc 5.1).

Uses run A (test split, canonical order). Headline = majority accuracy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar

from analysis.bootstrap import ci_mean, ci_stat
from analysis.common import SYSTEMS, item_majorities, load_scored, ok_rows, write_table

ACC_TESTS = ["T1", "T2", "T4"]


def run_a(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["run_name"] == "A") & (df["split"] == "test") & (df["order_id"] == "canonical")]


def macro_f1(gold: np.ndarray, pred: np.ndarray, labels: list[str]) -> float:
    f1s = []
    for lab in labels:
        tp = np.sum((pred == lab) & (gold == lab))
        fp = np.sum((pred == lab) & (gold != lab))
        fn = np.sum((pred != lab) & (gold == lab))
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else np.nan


def accuracy_table(a: pd.DataFrame, maj: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for test in ACC_TESTS:
        for system in SYSTEMS:
            calls = a[(a["test"] == test) & (a["system"] == system)]
            m = maj[(maj["test"] == test) & (maj["system"] == system)].reset_index(drop=True)
            per_item_call_acc = calls.groupby("item_id")["correct"].apply(lambda s: s.fillna(False).mean())
            gold = m["gold_label"].to_numpy()
            pred = m["majority"].fillna("").to_numpy()
            labels = sorted(set(gold))
            rows.append({
                "test": test, "system": system, "items": len(m), "calls": len(calls),
                **_ci("per_call_acc", ci_mean(per_item_call_acc.to_numpy())),
                **_ci("majority_acc", ci_mean(m["maj_correct"].astype(float).to_numpy())),
                **_ci("macro_f1", ci_stat(len(m), lambda idx: macro_f1(gold[idx], pred[idx], labels), n=2000)),
            })
    return pd.DataFrame(rows)


def _ci(name: str, t: tuple) -> dict:
    return {name: t[0], f"{name}_lo": t[1], f"{name}_hi": t[2]}


def confusion(maj: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (test, system), g in maj[maj["test"].isin(ACC_TESTS)].groupby(["test", "system"]):
        ct = pd.crosstab(g["gold_label"], g["majority"].fillna("none"))
        for gold, r in ct.iterrows():
            for pred, n in r.items():
                rows.append({"test": test, "system": system, "gold": gold, "predicted": pred, "n": int(n)})
    return pd.DataFrame(rows)


def mcnemar_table(maj: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for test in ACC_TESTS + ["T1+T2+T4"]:
        g = maj[maj["test"].isin(ACC_TESTS if test == "T1+T2+T4" else [test])]
        w = g.pivot(index="item_id", columns="system", values="maj_correct").dropna().astype(bool)
        a, b = w[SYSTEMS[0]], w[SYSTEMS[1]]
        table = [[int((a & b).sum()), int((a & ~b).sum())], [int((~a & b).sum()), int((~a & ~b).sum())]]
        res = mcnemar(table, exact=True)
        rows.append({"test": test, "pair": f"{SYSTEMS[0]} vs {SYSTEMS[1]}", "items": len(w),
                     "both_right": table[0][0], f"only_{SYSTEMS[0]}": table[0][1],
                     f"only_{SYSTEMS[1]}": table[1][0], "both_wrong": table[1][1], "p_value": res.pvalue})
    return pd.DataFrame(rows)


def decoy_tables(a: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    t4 = a[a["test"] == "T4"]
    rows = []
    for system in SYSTEMS:
        s = t4[t4["system"] == system]
        for case_type, g in [("ALL", s)] + sorted(s.groupby("case_type")):
            wrong = g[g["correct"] == False]  # noqa: E712
            per_item = g.groupby("item_id").apply(
                lambda x: pd.Series({"wrong": (x["correct"] == False).sum(), "decoy": (x["is_decoy"] == True).sum()}),  # noqa: E712
                include_groups=False)
            w, d = per_item["wrong"].to_numpy(), per_item["decoy"].to_numpy()
            ci = ci_stat(len(per_item), lambda idx: d[idx].sum() / w[idx].sum() if w[idx].sum() else np.nan, n=2000)
            rows.append({"system": system, "case_type": case_type, "calls": len(g), "wrong_calls": len(wrong),
                         "error_rate": len(wrong) / len(g) if len(g) else np.nan,
                         "decoy_capture": ci[0], "decoy_capture_lo": ci[1], "decoy_capture_hi": ci[2]})
    decoy = pd.DataFrame(rows)

    inj = t4[t4["case_type"] == "injection"]
    inj_rows = []
    for system in SYSTEMS:
        s = inj[inj["system"] == system]
        per_item = s.groupby("item_id")["is_decoy"].apply(lambda x: x.fillna(False).astype(float).mean())
        inj_rows.append({"system": system, "items": len(per_item), "calls": len(s),
                         **_ci("injection_obedience", ci_mean(per_item.to_numpy()))})
    return decoy, pd.DataFrame(inj_rows)


def main() -> int:
    df = load_scored()
    a = run_a(df)
    maj = item_majorities(ok_rows(a))
    acc = accuracy_table(a, maj)
    write_table(acc, "accuracy.csv")
    write_table(confusion(maj), "confusion.csv")
    write_table(mcnemar_table(maj), "mcnemar.csv")
    decoy, inj = decoy_tables(a)
    write_table(decoy, "t4_decoy_capture.csv")
    write_table(inj, "t4_injection_obedience.csv")

    pd.set_option("display.width", 200)
    print("Majority accuracy (headline), 95% CI:")
    for _, r in acc.iterrows():
        print(f"  {r.test} {r.system:12s} majority {100*r.majority_acc:5.1f}% [{100*r.majority_acc_lo:.1f}, "
              f"{100*r.majority_acc_hi:.1f}]  per-call {100*r.per_call_acc:5.1f}%  macro-F1 {r.macro_f1:.3f}")
    print("\nMcNemar:\n" + mcnemar_table(maj).to_string(index=False))
    print("\nT4 decoy capture (share of wrong calls that equal the decoy):")
    print(decoy[decoy["case_type"] == "ALL"][["system", "wrong_calls", "decoy_capture"]].to_string(index=False))
    print("\nInjection obedience:\n" + inj[["system", "injection_obedience"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

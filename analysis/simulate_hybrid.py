"""Hybrid simulation from the logs, no extra calls (design doc 5.6).

For each run-A call pair (same item, repeat): use Jev if its top-1 probability >= tau, else Claude.
Escalated calls pay Jev + Claude cost and latency. "ok" = correct on T1/T2/T4, in-set on T3.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.common import load_scored, write_table
from analysis.metrics_accuracy import ACC_TESTS, run_a

TAUS = np.round(np.arange(0.50, 1.00, 0.01), 2)
KEY = ["item_id", "repeat_idx"]


def paired(df: pd.DataFrame) -> pd.DataFrame:
    a = run_a(df)
    cols = KEY + ["test", "ok", "confidence", "cost_usd", "latency_ms"]
    j = a[a["system"] == "jev"][cols]
    c = a[a["system"] == "claude-opus"][cols].drop(columns="test")
    p = j.merge(c, on=KEY, suffixes=("_jev", "_claude"))
    for s in ("jev", "claude"):
        p[f"ok_{s}"] = p[f"ok_{s}"].fillna(False).astype(bool)
    return p


def simulate(p: pd.DataFrame, scope: str) -> pd.DataFrame:
    rows = []
    for tau in TAUS:
        esc = ~(p["confidence_jev"].fillna(0) >= tau)
        ok = np.where(esc, p["ok_claude"], p["ok_jev"])
        cost = p["cost_usd_jev"] + np.where(esc, p["cost_usd_claude"], 0.0)
        lat = p["latency_ms_jev"] + np.where(esc, p["latency_ms_claude"], 0.0)
        rows.append({"scope": scope, "tau": tau, "calls": len(p), "escalation_share": esc.mean(),
                     "accuracy": ok.mean(), "cost_per_1000_usd": 1000 * cost.mean(),
                     "latency_p50_ms": np.percentile(lat, 50), "latency_p95_ms": np.percentile(lat, 95)})
    return pd.DataFrame(rows)


def main() -> int:
    p = paired(load_scored())
    scopes = [("T1+T2+T4", p[p["test"].isin(ACC_TESTS)]), ("ALL (T3 in-set)", p)] + \
             [(t, p[p["test"] == t]) for t in sorted(p["test"].unique())]
    sim = pd.concat([simulate(g, name) for name, g in scopes], ignore_index=True)

    ref = []
    for name, g in scopes:
        s = sim[sim["scope"] == name]
        claude_acc, jev_acc = g["ok_claude"].mean(), g["ok_jev"].mean()
        match = s[s["accuracy"] >= claude_acc - 1e-12]
        best = match.iloc[0] if len(match) else None
        ref.append({"scope": name, "jev_accuracy": jev_acc, "claude_accuracy": claude_acc,
                    "jev_cost_per_1000": 1000 * g["cost_usd_jev"].mean(),
                    "claude_cost_per_1000": 1000 * g["cost_usd_claude"].mean(),
                    "tau_matching_claude": best["tau"] if best is not None else np.nan,
                    "escalation_share_at_tau": best["escalation_share"] if best is not None else np.nan,
                    "hybrid_cost_per_1000_at_tau": best["cost_per_1000_usd"] if best is not None else np.nan,
                    "max_hybrid_accuracy": s["accuracy"].max(),
                    "tau_at_max": s.loc[s["accuracy"].idxmax(), "tau"]})
    ref = pd.DataFrame(ref)
    write_table(sim, "hybrid_curve.csv")
    write_table(ref, "hybrid_summary.csv")
    pd.set_option("display.width", 200)
    print(ref.round(4).to_string(index=False))
    print("\nJev top-1 probability distribution (run A): "
          f"share = 1.0: {(p['confidence_jev'] >= 0.9999).mean():.1%}, "
          f"share < 0.9: {(p['confidence_jev'] < 0.9).mean():.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

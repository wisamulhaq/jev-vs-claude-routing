"""Article figures from the metric tables in reports/tables (design doc 7.10)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis.common import FIGURES_DIR, SYSTEMS, TABLES_DIR  # noqa: E402

COLORS = {"jev": "#2a7ab9", "claude-opus": "#d9822b"}


def _read(name: str) -> pd.DataFrame | None:
    p = TABLES_DIR / name
    return pd.read_csv(p) if p.exists() else None


def _save(fig, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=150)
    plt.close(fig)
    print(f"wrote {FIGURES_DIR / name}")


def _bars(ax, labels, series: dict[str, tuple], ylabel: str):
    x = np.arange(len(labels))
    w = 0.38
    for i, (system, (est, lo, hi)) in enumerate(series.items()):
        est, lo, hi = map(np.asarray, (est, lo, hi))
        ax.bar(x + (i - 0.5) * w, est, w, yerr=[est - lo, hi - est], capsize=3,
               label=system, color=COLORS[system])
    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.legend()


def accuracy():
    acc, t3 = _read("accuracy.csv"), _read("t3_summary.csv")
    if acc is None:
        return
    tests = list(acc["test"].unique())
    series = {}
    for s in SYSTEMS:
        a = acc[acc["system"] == s].set_index("test").loc[tests]
        est, lo, hi = list(a["majority_acc"]), list(a["majority_acc_lo"]), list(a["majority_acc_hi"])
        if t3 is not None:
            r = t3[t3["system"] == s].iloc[0]
            est, lo, hi = est + [r["majority_in_set"]], lo + [r["majority_in_set_lo"]], hi + [r["majority_in_set_hi"]]
        series[s] = (est, lo, hi)
    labels = tests + (["T3 (in-set)"] if t3 is not None else [])
    fig, ax = plt.subplots(figsize=(7, 4))
    _bars(ax, labels, series, "majority accuracy (95% CI)")
    ax.set_ylim(0, 1.05)
    _save(fig, "accuracy_by_test.png")


def reliability():
    bins = _read("reliability_bins.csv")
    if bins is None:
        return
    fig, axes = plt.subplots(1, len(SYSTEMS), figsize=(9, 4), sharey=True)
    for ax, s in zip(axes, SYSTEMS):
        b = bins[(bins["system"] == s) & (bins["calls"] > 0)]
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.plot(b["mean_confidence"], b["accuracy"], "o-", color=COLORS[s])
        for _, r in b.iterrows():
            ax.annotate(str(int(r["calls"])), (r["mean_confidence"], r["accuracy"]), fontsize=7,
                        xytext=(3, -10), textcoords="offset points")
        ax.set_title(s)
        ax.set_xlabel("confidence")
    axes[0].set_ylabel("accuracy")
    _save(fig, "reliability.png")


def confidence_hist():
    h = _read("confidence_histogram.csv")
    if h is None:
        return
    fig, axes = plt.subplots(1, len(SYSTEMS), figsize=(9, 3.5), sharey=False)
    for ax, s in zip(axes, SYSTEMS):
        g = h[h["system"] == s]
        ax.bar(g["conf_lo"], g["calls"], width=0.01, align="edge", color=COLORS[s])
        ax.set_title(s)
        ax.set_xlabel("confidence of chosen route")
    axes[0].set_ylabel("calls")
    _save(fig, "confidence_histogram.png")


def hybrid():
    curve, summ = _read("hybrid_curve.csv"), _read("hybrid_summary.csv")
    if curve is None:
        return
    scope = "T1+T2+T4"
    c = curve[curve["scope"] == scope]
    r = summ[summ["scope"] == scope].iloc[0]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(c["cost_per_1000_usd"], c["accuracy"], "-", color="grey", lw=1)
    sc = ax.scatter(c["cost_per_1000_usd"], c["accuracy"], c=c["tau"], cmap="viridis", s=18, zorder=3)
    fig.colorbar(sc, ax=ax, label="τ")
    ax.scatter([r["jev_cost_per_1000"]], [r["jev_accuracy"]], marker="s", s=60, color=COLORS["jev"], label="jev", zorder=4)
    ax.scatter([r["claude_cost_per_1000"]], [r["claude_accuracy"]], marker="D", s=60,
               color=COLORS["claude-opus"], label="claude-opus", zorder=4)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlabel("cost per 1,000 decisions (USD)")
    ax.set_ylabel(f"accuracy ({scope}, per call)")
    ax.legend()
    _save(fig, "hybrid_pareto.png")


def latency():
    lat = _read("latency.csv")
    if lat is None:
        return
    lat = lat[lat["test"] == "ALL"].set_index("system")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    cols = ["p50_ms", "p95_ms", "p99_ms"]
    x = np.arange(len(cols))
    for i, s in enumerate(SYSTEMS):
        ax.bar(x + (i - 0.5) * 0.38, lat.loc[s, cols], 0.38, label=s, color=COLORS[s])
    ax.set_xticks(x, ["p50", "p95", "p99"])
    ax.set_yscale("log")
    ax.set_ylabel("latency (ms, log scale)")
    ax.legend()
    _save(fig, "latency.png")


def decoy():
    d = _read("t4_decoy_capture.csv")
    if d is None:
        return
    d = d[d["case_type"] != "ALL"]
    types = sorted(d["case_type"].unique())
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(types))
    for i, s in enumerate(SYSTEMS):
        g = d[d["system"] == s].set_index("case_type").reindex(types)
        ax.bar(x + (i - 0.5) * 0.38, g["error_rate"], 0.38, label=s, color=COLORS[s])
    ax.set_xticks(x, types, rotation=35, ha="right")
    ax.set_ylabel("T4 error rate (per call)")
    ax.legend()
    _save(fig, "t4_errors_by_trap.png")


def margins():
    u = _read("uncertainty_by_test.csv")
    if u is None:
        return
    tests = ["T1", "T2", "T3"]
    series = {s: tuple(list(u[u["system"] == s].set_index("test").loc[tests, c])
                       for c in ("mean_margin", "mean_margin_lo", "mean_margin_hi")) for s in SYSTEMS}
    fig, ax = plt.subplots(figsize=(6, 3.5))
    _bars(ax, tests, series, "mean margin p(top1) − p(top2)")
    _save(fig, "margin_by_test.png")


def main() -> int:
    for fn in (accuracy, reliability, confidence_hist, hybrid, latency, decoy, margins):
        fn()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

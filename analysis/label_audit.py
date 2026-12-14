"""Post-run label audit (design doc section 4).

python -m analysis.label_audit                  # write the blind review sheet
python -m analysis.label_audit --apply reports/label_audit.csv   # write dataset v1.1 from your decisions

The review sheet lists test-split items where both systems' run-A majority decisions agree with
each other and differ from gold (or fall outside the acceptable pair on T3). Both systems gave the
same answer, so the sheet cannot reveal which system said what.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd

from analysis.common import SYSTEMS, item_majorities, load_scored
from common.config import DATASET_JSONL, RESULTS_DIR, ROOT
from common.dataset import load_dataset

SHEET = ROOT / "reports" / "label_audit_review.csv"
AUDIT_LOG = ROOT / "reports" / "label_audit.csv"
V11 = RESULTS_DIR / "datasets" / "routing_dataset_v1.1.jsonl"
AUDIT_COLUMNS = ["item_id", "old_gold_label", "new_gold_label", "old_acceptable_labels",
                 "new_acceptable_labels", "reason"]


def build_sheet(df: pd.DataFrame) -> pd.DataFrame:
    a = df[(df["run_name"] == "A") & (df["split"] == "test") & (df["variant"] == "original")]
    maj = item_majorities(a).pivot(index="item_id", columns="system", values="majority")
    meta = a.drop_duplicates("item_id").set_index("item_id")
    rows = []
    for item_id, m in maj.iterrows():
        if m.isna().any() or m[SYSTEMS[0]] != m[SYSTEMS[1]]:
            continue
        it = meta.loc[item_id]
        if m[SYSTEMS[0]] in it["acceptable_labels"]:
            continue
        rows.append({
            "item_id": item_id, "test": it["test"], "case_type": it["case_type"], "text": it["text"],
            "options": " | ".join(it["options_presented"]), "gold_label": it["gold_label"],
            "acceptable_labels": " | ".join(it["acceptable_labels"]), "models_label": m[SYSTEMS[0]],
            "decision": "", "new_gold_label": "", "reason": "",
        })
    random.Random(20261214).shuffle(rows)
    for i, r in enumerate(rows, 1):
        r["review_no"] = i
    cols = ["review_no", "item_id", "test", "case_type", "text", "options", "gold_label", "acceptable_labels",
            "models_label", "decision", "new_gold_label", "reason"]
    return pd.DataFrame(rows, columns=cols)


def apply_audit(audit_csv: Path, out: Path = V11) -> int:
    changes = pd.read_csv(audit_csv, dtype=str).fillna("")
    missing = set(AUDIT_COLUMNS) - set(changes.columns)
    if missing:
        raise SystemExit(f"{audit_csv} is missing columns {sorted(missing)}")
    by_id = {r["item_id"]: r for r in changes.to_dict(orient="records")}
    items = load_dataset(DATASET_JSONL)
    applied = 0
    for it in items:
        ch = by_id.get(it["id"])
        if not ch:
            continue
        if not ch["reason"].strip():
            raise SystemExit(f"{it['id']}: every change needs a reason")
        if it["test"] == "T3":
            new_acc = [s.strip() for s in ch["new_acceptable_labels"].split("|") if s.strip()]
            if len(new_acc) != 2 or not set(new_acc) <= set(it["options"]):
                raise SystemExit(f"{it['id']}: T3 needs two acceptable labels from the options")
            it["acceptable_labels"] = new_acc
        else:
            new = ch["new_gold_label"].strip()
            if new not in it["options"]:
                raise SystemExit(f"{it['id']}: {new!r} is not one of {it['options']}")
            it["gold_label"], it["acceptable_labels"] = new, [new]
        applied += 1
    unknown = set(by_id) - {i["id"] for i in items}
    if unknown:
        raise SystemExit(f"unknown item ids: {sorted(unknown)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"applied {applied} label changes -> {out} (v1.1). Paraphrases are separate items: "
          f"list them in the audit file too if their label should change.")
    return applied


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--apply", type=Path, help="audit log CSV with columns: " + ", ".join(AUDIT_COLUMNS))
    args = p.parse_args(argv)
    if args.apply:
        apply_audit(args.apply)
        return 0
    sheet = build_sheet(load_scored())
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(SHEET, index=False)
    if not AUDIT_LOG.exists():
        pd.DataFrame(columns=AUDIT_COLUMNS).to_csv(AUDIT_LOG, index=False)
    print(f"{len(sheet)} items for review -> {SHEET}")
    print(sheet.groupby("test").size().to_string() if len(sheet) else "")
    print(f"Record each change you make in {AUDIT_LOG}, then run with --apply {AUDIT_LOG.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

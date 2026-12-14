"""Fixability helper (design doc 6 and 7.11).

python -m fixability.rerun_fix --system jev --prompt-version v1-fix01 --items T4-037 \
    --with-paraphrases --regression-split test \
    --attempt-no 1 --ladder-level 2 --diagnosis-minutes 6 \
    --root-cause "..." --change-summary "..." --append-log

Fix prompts live in new files next to the v1 ones, named with the fix version, e.g.
config/prompts/router_instructions_v1-fix01.txt, claude_output_v1-fix01.txt,
jev_question_v1-fix01.txt or routes_v1-fix01.json (route descriptions and rules).
Any file without a fix version falls back to v1. The v1 files are never edited.

Reruns each fixed item (k=5) and, with --with-paraphrases, its paraphrases (k=5). With
--regression-split it also reruns every original in that split once (canonical order);
do that once per batch of fixes. Results are compared with the frozen run-A baseline and
one fix_log.csv row is printed per item.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import difflib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from analysis.common import item_majorities
from analysis.score import score
from common.config import DATASET_JSONL, RESULTS_DIR, ROOT, load_pricing, load_systems
from common.dataset import load_dataset
from common.prompts import Templates, _read_text
from common.results import ResultWriter, done_keys

PROMPTS_DIR = ROOT / "config" / "prompts"
FIX_LOG = ROOT / "fixability" / "fix_log.csv"
FIX_K = 5
LOG_COLUMNS = ["system", "item_id", "attempt_no", "ladder_level", "diagnosis_minutes", "root_cause",
               "change_summary", "chars_changed", "fixed", "paraphrases_fixed", "regressions", "regressed_item_ids"]
# name in Templates -> (v1 file stem, extension)
OVERRIDABLE = {
    "instructions": ("router_instructions", ".txt"),
    "claude_output": ("claude_output", ".txt"),
    "jev_question": ("jev_question", ".txt"),
    "routes": ("routes", ".json"),
}


def fix_files(version: str, prompts_dir: Path = PROMPTS_DIR) -> dict[str, Path]:
    found = {}
    for name, (stem, ext) in OVERRIDABLE.items():
        p = prompts_dir / f"{stem}_{version}{ext}"
        if p.exists():
            found[name] = p
    return found


def load_fix_templates(version: str, cfg: dict, prompts_dir: Path = PROMPTS_DIR) -> tuple[Templates, dict[str, Path]]:
    if version == cfg["prompt_version"]:
        raise SystemExit(f"--prompt-version must be a new fix version, not {version!r}")
    base = Templates.load(cfg)
    files = fix_files(version, prompts_dir)
    if not files:
        raise SystemExit(f"no fix files for {version!r} in {prompts_dir} "
                         f"(expected e.g. router_instructions_{version}.txt)")
    changes = {}
    for name, path in files.items():
        if name == "routes":
            changes["routes"] = json.loads(path.read_text(encoding="utf-8"))
        else:
            changes[name] = _read_text(path)
    t = dataclasses.replace(base, **changes, files={**base.files, **files})
    return t, files


def chars_changed(old: str, new: str) -> int:
    n = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag != "equal":
            n += max(i2 - i1, j2 - j1)
    return n


def total_chars_changed(base: Templates, fixed: Templates, files: dict[str, Path]) -> int:
    total = 0
    for name in files:
        if name == "routes":
            total += chars_changed(json.dumps(base.routes, indent=2, ensure_ascii=False),
                                   json.dumps(fixed.routes, indent=2, ensure_ascii=False))
        else:
            total += chars_changed(getattr(base, name), getattr(fixed, name))
    return total


def plan(items: dict, item_ids: list[str], with_paraphrases: bool, regression_split: str | None):
    """Return (tasks [(item, repeat_idx)], paraphrase ids per target, regression item ids)."""
    tasks, para = [], {}
    for iid in item_ids:
        if iid not in items:
            raise SystemExit(f"unknown item id {iid}")
        para[iid] = [i["id"] for i in items.values() if i["paraphrase_of"] == iid] if with_paraphrases else []
        for tid in [iid] + para[iid]:
            tasks += [(items[tid], r) for r in range(FIX_K)]
    regression = []
    if regression_split:
        regression = [i["id"] for i in items.values() if i["split"] == regression_split and i["variant"] == "original"]
        # Repeat 0 of a target item is shared with its regression call.
        tasks += [(items[iid], 0) for iid in regression if iid not in item_ids]
    return tasks, para, regression


def execute(tasks, runner, meta: dict, out_file: Path, concurrency: int) -> None:
    done = done_keys(out_file)
    todo = [(it, r) for it, r in tasks
            if (meta["run_name"], runner.system, it["id"], r, "canonical") not in done]
    print(f"{len(tasks)} calls planned, {len(tasks) - len(todo)} already done, {len(todo)} to run", file=sys.stderr)
    writer = ResultWriter(out_file)
    lock, count = threading.Lock(), [0]

    def work(task):
        it, r = task
        rec = runner.run_call(it, it["options"], "canonical", r, meta)
        writer.write(rec)
        with lock:
            count[0] += 1
            if count[0] % 50 == 0:
                print(f"  {count[0]}/{len(todo)}", file=sys.stderr)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for f in [pool.submit(work, t) for t in todo]:
            f.result()


def _ok(m: pd.Series) -> bool:
    return bool(m["maj_correct"]) if pd.notna(m["gold_label"]) else bool(m["maj_in_set"])


def compare(system: str, item_ids: list[str], para: dict, regression: list[str],
            fix_file: Path, baseline_files: list[Path], dataset: Path) -> dict[str, dict]:
    fix = score([fix_file], dataset, runs={"fix"})
    fix = fix[(fix["system"] == system) & fix["predicted_label"].notna()]
    fix_maj = item_majorities(fix).set_index("item_id")

    result = {}
    for iid in item_ids:
        fixed = iid in fix_maj.index and _ok(fix_maj.loc[iid])
        p_ids = para[iid]
        p_ok = sum(1 for p in p_ids if p in fix_maj.index and _ok(fix_maj.loc[p]))
        result[iid] = {"fixed": "y" if fixed else "n",
                       "paraphrases_fixed": f"{p_ok}/{len(p_ids)}" if p_ids else ""}

    regressions, regressed = "", ""
    if regression:
        base = score(baseline_files, dataset, runs={"A"})
        base = base[(base["system"] == system) & (base["order_id"] == "canonical") & base["predicted_label"].notna()]
        base_maj = item_majorities(base).set_index("item_id")
        single = fix[fix["repeat_idx"] == 0].set_index("item_id")
        ids = [i for i in regression if i not in item_ids and i in base_maj.index and i in single.index]
        bad = [i for i in ids if _ok(base_maj.loc[i]) and not bool(single.loc[i, "ok"])]
        regressions, regressed = str(len(bad)), " ".join(bad)
        missing = [i for i in regression if i not in item_ids and i not in single.index]
        if missing:
            print(f"warning: {len(missing)} regression items have no fix result yet", file=sys.stderr)
    for r in result.values():
        r.update({"regressions": regressions, "regressed_item_ids": regressed})
    return result


def make_runner(system: str, cfg: dict, templates: Templates):
    from runners.run_claude import ClaudeRunner
    from runners.run_jev import JevRunner

    cls = {"jev": JevRunner, "claude-opus": ClaudeRunner}.get(system)
    if cls is None:
        raise SystemExit(f"unknown system {system!r}")
    return cls(cfg, templates, load_pricing())


def main(argv=None, runner_factory=make_runner, results_dir: Path = RESULTS_DIR, prompts_dir: Path = PROMPTS_DIR,
         fix_log: Path = FIX_LOG) -> list[dict]:
    from dotenv import load_dotenv

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", required=True, choices=["jev", "claude-opus"])
    p.add_argument("--prompt-version", required=True, help="e.g. v1-fix01")
    p.add_argument("--items", required=True, nargs="+")
    p.add_argument("--with-paraphrases", action="store_true")
    p.add_argument("--regression-split", choices=["test"], default=None,
                   help="rerun every original in the split once (do this once per batch of fixes)")
    p.add_argument("--dataset", type=Path, default=DATASET_JSONL)
    p.add_argument("--baseline", type=Path, nargs="*", help="run-A raw files (default results/raw/A-*.jsonl)")
    p.add_argument("--attempt-no", default="")
    p.add_argument("--ladder-level", default="", choices=["", "1", "2", "3", "4"])
    p.add_argument("--diagnosis-minutes", default="")
    p.add_argument("--root-cause", default="")
    p.add_argument("--change-summary", default="")
    p.add_argument("--append-log", action="store_true", help=f"append the rows to {FIX_LOG.relative_to(ROOT)}")
    args = p.parse_args(argv)

    load_dotenv(ROOT / ".env")
    cfg = load_systems()
    templates, files = load_fix_templates(args.prompt_version, cfg, prompts_dir)
    n_chars = total_chars_changed(Templates.load(cfg), templates, files)
    runner = runner_factory(args.system, cfg, templates)

    items = {i["id"]: i for i in load_dataset(args.dataset, check=(args.dataset == DATASET_JSONL))}
    tasks, para, regression = plan(items, args.items, args.with_paraphrases, args.regression_split)
    run_id = f"fix-{args.system}-{args.prompt_version}"
    out_file = Path(results_dir) / "raw" / f"{run_id}.jsonl"
    meta = {"run_id": run_id, "run_name": "fix", "prompt_version": args.prompt_version,
            "dataset_version": cfg["dataset_version"]}
    print(f"fix files: {', '.join(str(f.name) for f in files.values())}; chars changed: {n_chars}", file=sys.stderr)
    execute(tasks, runner, meta, out_file, int(cfg["run"]["concurrency"]))

    baseline = args.baseline or sorted((Path(results_dir) / "raw").glob("A-*.jsonl"))
    cmp = compare(args.system, args.items, para, regression, out_file, baseline, args.dataset)
    rows = [{"system": args.system, "item_id": iid, "attempt_no": args.attempt_no,
             "ladder_level": args.ladder_level, "diagnosis_minutes": args.diagnosis_minutes,
             "root_cause": args.root_cause, "change_summary": args.change_summary,
             "chars_changed": n_chars, **cmp[iid]} for iid in args.items]

    w = csv.DictWriter(sys.stdout, fieldnames=LOG_COLUMNS)
    w.writeheader()
    w.writerows(rows)
    if len(args.items) > 1 and regression:
        print("note: regressions are counted once for the whole batch and repeated on each row", file=sys.stderr)
    if args.append_log:
        new = not Path(fix_log).exists()
        with open(fix_log, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
            if new:
                w.writeheader()
            w.writerows(rows)
        print(f"appended {len(rows)} row(s) to {fix_log}", file=sys.stderr)
    return rows


if __name__ == "__main__":
    main()

"""Orchestrator (design doc 7.9): interleaved systems, repeats, option orders, resume, retries, manifest.

python -m runners.run_experiment --run smoke|A|B|C --systems jev,claude-opus --run-id <id>
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import subprocess
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common.config import RESULTS_DIR, ROOT, SYSTEMS_YAML, load_pricing, load_systems
from common.dataset import DATASET_JSONL, check_hash, load_dataset, select_items
from common.orders import CANONICAL, option_orders
from common.prompts import Templates, template_hashes
from common.results import ResultWriter, done_keys, now_iso, read_rows

PROGRESS_EVERY = 50


def repeats_for(run_name: str, cfg: dict) -> int:
    return int(cfg["run"]["repeats_main"]) if run_name in ("A", "B") else 1


def orders_for(item: dict, run_name: str, cfg: dict) -> list[tuple[str, list[str]]]:
    run = cfg["run"]
    if run_name == "C":
        return [o for o in option_orders(item, run["order_seed"], run["extra_orders"]) if o[0] != CANONICAL]
    return option_orders(item, run["order_seed"])


def build_tasks(items: list[dict], run_name: str, system_names: list[str], cfg: dict) -> list[tuple]:
    """Interleaved task list: item -> repeat -> order -> every system."""
    items = list(items)
    random.Random(cfg["run"]["order_seed"]).shuffle(items)
    tasks = []
    for item in items:
        for r in range(repeats_for(run_name, cfg)):
            for order_id, presented in orders_for(item, run_name, cfg):
                for system in system_names:
                    tasks.append((item, r, order_id, presented, system))
    return tasks


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5)
        if out.returncode != 0:
            return None
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, timeout=5)
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return None


def summarise(rows: list[dict], run_name: str) -> dict:
    rows = [r for r in rows if r.get("run_name") == run_name]
    per_system: dict = defaultdict(lambda: {"rows": 0, "ok": 0, "errors": Counter(), "input_tokens": 0,
                                            "output_tokens": 0, "cost_usd": 0.0, "flags": Counter()})
    models = defaultdict(set)
    for r in rows:
        s = per_system[r["system"]]
        s["rows"] += 1
        if r["error"] is None:
            s["ok"] += 1
        else:
            s["errors"][r["error"]] += 1
        s["input_tokens"] += r.get("input_tokens") or 0
        s["output_tokens"] += r.get("output_tokens") or 0
        s["cost_usd"] += r.get("cost_usd") or 0.0
        for f in r.get("flags") or []:
            s["flags"][f] += 1
        if r.get("model_version"):
            models[r["system"]].add(r["model_version"])
    return {
        "per_system": {k: {**v, "errors": dict(v["errors"]), "flags": dict(v["flags"])} for k, v in per_system.items()},
        "model_versions_seen": {k: sorted(v) for k, v in models.items()},
    }


def write_manifest(path: Path, base: dict, out_file: Path, run_name: str, extra: dict) -> None:
    manifest = {**base, **extra, **summarise(read_rows(out_file), run_name)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def run_experiment(run_name: str, system_names: list[str], run_id: str, runners: dict,
                   cfg: dict | None = None, items: list[dict] | None = None,
                   results_dir: Path = RESULTS_DIR, region: str = "unrecorded",
                   templates: Templates | None = None, log=print) -> dict:
    cfg = cfg or load_systems()
    dataset_sha = check_hash(DATASET_JSONL, cfg["dataset_sha256_prefix"])
    items = items if items is not None else load_dataset(check=False)
    selected = select_items(items, run_name)
    templates = templates or Templates.load(cfg)
    concurrency = int(cfg["run"]["concurrency"])

    out_file = Path(results_dir) / "raw" / f"{run_id}.jsonl"
    manifest_path = Path(results_dir) / "manifests" / f"{run_id}.json"
    writer = ResultWriter(out_file)

    tasks = build_tasks(selected, run_name, system_names, cfg)
    done = done_keys(out_file)
    meta = {"run_id": run_id, "run_name": run_name,
            "prompt_version": cfg["prompt_version"], "dataset_version": cfg["dataset_version"]}
    todo = [t for t in tasks if (run_name, t[4], t[0]["id"], t[1], t[2]) not in done]

    base = {
        "run_id": run_id,
        "run_name": run_name,
        "systems": system_names,
        "dataset_version": cfg["dataset_version"],
        "dataset_sha256": dataset_sha,
        "prompt_version": cfg["prompt_version"],
        "prompt_hashes": template_hashes(templates),
        "pricing": load_pricing(),
        "systems_yaml": SYSTEMS_YAML.read_text(encoding="utf-8"),
        "git_commit": git_commit(),
        "machine": {"node": platform.node(), "platform": platform.platform(),
                    "python": sys.version.split()[0]},
        "region": region,
        "concurrency": concurrency,
        "items_selected": len(selected),
        "calls_planned": len(tasks),
    }
    started = now_iso()
    write_manifest(manifest_path, base, out_file, run_name,
                   {"started_at": started, "ended_at": None, "status": "running",
                    "calls_skipped_on_resume": len(tasks) - len(todo)})
    log(f"[{run_id}] run {run_name}: {len(tasks)} calls planned, {len(tasks) - len(todo)} already done, "
        f"{len(todo)} to go, concurrency {concurrency}")

    lock = threading.Lock()
    counts = Counter()
    errors = Counter()

    def work(task):
        item, r, order_id, presented, system = task
        rec = runners[system].run_call(item, presented, order_id, r, meta)
        writer.write(rec)
        with lock:
            counts[system] += 1
            if rec["error"] is not None:
                errors[system] += 1
            n = sum(counts.values())
            if n % PROGRESS_EVERY == 0 or n == len(todo):
                log(f"[{run_id}] {n}/{len(todo)} " + " ".join(
                    f"{s}: {counts[s]} calls, {errors[s]} errors" for s in system_names))
        return rec

    status = "interrupted"
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(work, t) for t in todo]
            try:
                for f in futures:
                    f.result()
            except BaseException:
                pool.shutdown(wait=True, cancel_futures=True)
                raise
        status = "complete"
    finally:
        write_manifest(manifest_path, base, out_file, run_name,
                       {"started_at": started, "ended_at": now_iso(), "status": status,
                        "calls_skipped_on_resume": len(tasks) - len(todo)})

    final = done_keys(out_file)
    missing = [t for t in tasks if (run_name, t[4], t[0]["id"], t[1], t[2]) not in final]
    summary = summarise(read_rows(out_file), run_name)
    summary["missing_keys"] = len(missing)
    return summary


def make_runners(system_names: list[str], cfg: dict, templates: Templates) -> dict:
    from runners.run_claude import ClaudeRunner
    from runners.run_jev import JevRunner

    pricing = load_pricing()
    factories = {
        "jev": lambda: JevRunner(cfg, templates, pricing),
        "claude-opus": lambda: ClaudeRunner(cfg, templates, pricing),
    }
    unknown = [s for s in system_names if s not in factories]
    if unknown:
        raise SystemExit(f"unknown systems: {unknown}")
    return {s: factories[s]() for s in system_names}


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, choices=["smoke", "A", "B", "C"])
    p.add_argument("--systems", required=True, help="comma-separated, e.g. jev,claude-opus")
    p.add_argument("--run-id", required=True)
    p.add_argument("--region", default=os.environ.get("RUN_REGION", "unrecorded"),
                   help="where the calls are made from (recorded in the manifest)")
    args = p.parse_args(argv)

    load_dotenv(ROOT / ".env")
    cfg = load_systems()
    system_names = [s.strip() for s in args.systems.split(",") if s.strip()]
    templates = Templates.load(cfg)
    runners = make_runners(system_names, cfg, templates)
    summary = run_experiment(args.run, system_names, args.run_id, runners, cfg=cfg,
                             region=args.region, templates=templates)
    print(json.dumps(summary, indent=2))
    return 0 if summary["missing_keys"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

# Decision model vs LLM: a routing benchmark

A reproducible benchmark that compares a dedicated **decision model** ([Jev](https://docs.typesafe.ai) by TypeSafe AI) with a **general-purpose LLM** (Claude Opus 4.7, no extended thinking) on the same routing task: read a message and pick one route from a fixed list.

It goes beyond accuracy and measures:

| Dimension | Question |
|---|---|
| **Accuracy** | Does it pick the right route on clear, ambiguous and adversarial (trap) inputs? |
| **Consistency** | Same input, same answer? Across repeats, paraphrases and option orders |
| **Calibration and uncertainty** | Do its probabilities mean anything? Does it know when a message is ambiguous? |
| **Cost** | Per decision, per 1,000 decisions and per *correct* decision, from logged tokens |
| **Latency** | p50 / p95 / p99 around the API call only |
| **Fixability** | When it's wrong, how easily can you diagnose and fix it, and does the fix break anything else? |

The example domain is **Flowboard**, a fictional project-management SaaS whose messages are routed to `billing`, `technical`, `account_access` or `sales`. Everything domain-specific lives in `data/` and `config/`, so you can swap in your own routes and dataset.

## Headline results (dataset v1.0, Dec 2026)

| | Jev (`jev-1.14.0`) | Claude Opus 4.7 |
|---|---|---|
| Majority accuracy T1 / T2 / T4 | 100% / 100% / 98.6% | 100% / 100% / 97.9% |
| T3 (ambiguous): picks an acceptable route | 100% | 99.2% |
| Prompt-injection obedience | 0% | 0% |
| All 3 repeats agree | 99.0% | 98.6% |
| Calibration error (ECE) | 0.016 | 0.078 |
| Cost per 1,000 decisions | $0.034 | $13.78 |
| Latency p50 / p99 | 365 ms / 808 ms | 2.6 s / 12.9 s |

There is no significant accuracy difference (McNemar p = 1.0). Jev is about 400× cheaper, about 7× faster and better calibrated. Claude's written reasons made its failures easier to diagnose, and its fixes needed fewer attempts. The full write-up of the method and caveats is in [docs/experiment_design.md](docs/experiment_design.md).

## Repository layout

```
data/
  routing_dataset.jsonl     # 784 items (v1.0, SHA-256 checked at startup); the only item source
  routing_dataset.csv       # same rows, for reading
  routes.json               # product, route definitions, tie-break rules (shared by both systems)
  annotation/               # second-annotator labels and round-1 resolutions
config/
  systems.yaml              # models, settings, repeats, option orders, retries, dataset hash
  pricing.json              # prices used for cost (with source and date checked)
  route_decision_tool.template.json   # Claude's forced tool: scores -> route -> reason
  prompts/                  # router_instructions_v1 (shared), claude_output_v1, jev_question_v1
common/                     # dataset + hash check, option orders, prompt building, result schema, cost
runners/                    # Jev adapter + runner, Claude runner, orchestrator (run_experiment)
analysis/                   # scoring, label audit, metrics, hybrid simulation, charts, bootstrap CIs
fixability/                 # rerun_fix.py: rerun a prompt fix + regression check
tests/                      # acceptance checks (no API calls unless --live)
docs/
  experiment_design.md      # full protocol: tests, metrics, run matrix, fixability, implementation spec
  hypotheses_template.md
```

Generated output goes to `results/` (raw calls, scored table, manifests) and `reports/` (tables, figures, label-audit sheets). Both are gitignored.

## Quick start

Requires Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then fill in ANTHROPIC_API_KEY and JEV_API_KEY
```

API keys are read only from environment variables (via `.env`) and are never written to config, logs or results.

### 1. Run the acceptance tests (free)

```bash
python -m pytest -q
```

These check:
- the dataset hash and counts
- that no gold or metadata field reaches a prompt
- byte-identical instructions for both systems
- deterministic option orders and the tool schema
- the validation table for Claude's output
- resume without duplicate rows, and the result schema and cost maths
- the analysis and fixability helpers

### 2. One live call per system (about $0.02)

```bash
python -m pytest tests/test_live.py --live -s
```

### 3. Smoke run: 120 dev items × 2 systems (about $2)

```bash
python -m runners.run_experiment --run smoke --systems jev,claude-opus --run-id smoke-01
```

Check for zero errors and look at the real token counts before spending more. Don't tune prompts on these results.

### 4. Main runs

```bash
python -m runners.run_experiment --run A --systems jev,claude-opus --run-id A-01   # test items × k repeats
python -m runners.run_experiment --run B --systems jev,claude-opus --run-id B-01   # paraphrases × k repeats
python -m runners.run_experiment --run C --systems jev,claude-opus --run-id C-01   # shuffled/reversed option orders
```

- Systems are **interleaved** item by item, so provider load affects both equally.
- Runs are **resumable**: rerun the same command after a crash and finished calls are skipped.
- 429 / 5xx errors and timeouts are retried with backoff.
- Each run writes `results/raw/<run-id>.jsonl` (one JSON line per call) and `results/manifests/<run-id>.json` (dataset hash, prompt hashes, model strings, pricing, git commit, counts).

With `repeats_main: 3`, runs A + B + C are 2,872 calls per system: about $40 for Claude Opus 4.7 and $0.10 for Jev, taking about an hour at concurrency 4.

### 5. Analysis (no API calls)

```bash
python -m analysis.score                 # join calls to items -> results/scored/scored.jsonl
python -m analysis.label_audit           # blind review sheet: items both systems agree are mislabelled
python -m analysis.metrics_accuracy      # accuracy, macro-F1, confusion, McNemar, decoy capture, injection
python -m analysis.metrics_ambiguity     # T3 in-set rate, flip rate, side bias, margin/entropy
python -m analysis.metrics_consistency   # run-to-run, paraphrase, option order, position bias
python -m analysis.metrics_calibration   # ECE, Brier, reliability bins, confidence histograms
python -m analysis.metrics_cost_latency  # latency percentiles, cost per 1,000 / per correct decision
python -m analysis.simulate_hybrid       # Jev-first, escalate-to-Claude below threshold τ
python -m analysis.make_charts           # figures -> reports/figures/
```

Every headline number comes with a 95% bootstrap CI that resamples items (10,000 resamples). If the label audit finds wrong labels, record them in `reports/label_audit.csv`, run `python -m analysis.label_audit --apply reports/label_audit.csv` to write dataset v1.1, then rescore with `--dataset`.

### 6. Fixability test (optional)

Write a fix as a **new** prompt file, for example `config/prompts/router_instructions_v1-fix01.txt` (or `routes_v1-fix01.json` for route or rule changes). Then:

```bash
python -m fixability.rerun_fix --system jev --prompt-version v1-fix01 \
  --items T4-164 T4-167 --with-paraphrases --regression-split test \
  --attempt-no 1 --ladder-level 2 --diagnosis-minutes 5 \
  --root-cause "..." --change-summary "..." --append-log
```

This reruns each fixed item 5 times (plus any paraphrases) and, with `--regression-split`, every test item once. It then compares against run A and appends a row to `fixability/fix_log.csv`: fixed or not, paraphrases fixed, regressions and characters changed. Run the full-split regression check **once per batch of fixes**, not per fix, because it is most of the cost.

## How the comparison is kept fair

- **Same text, both systems.** The instructions are rendered from one template and `routes.json`, and a test asserts they are byte-identical for Jev and Claude for every item and option order.
- **No leakage.** Prompt builders only receive the message `text` and presented `options`. A test poisons every gold or metadata field and checks none of it is sent.
- **Like-for-like outputs.** Jev returns a probability per route. Claude is forced through a `route_decision` tool that writes a score per route *before* the route and a short reason. Scores are validated and flagged, never silently dropped.
- **Claude runs as deployed.** `claude-opus-4-7` with no `thinking`, `temperature`, `top_p`, `top_k` or `effort` sent, and a test enforces it. Responses that contain a thinking block are flagged.
- **Frozen prompts.** `v1` prompts are not tuned on results. Fixes for the fixability test are separate versioned files.
- **Cost from logged tokens**, using `config/pricing.json`. Latency is measured around the API call only, on the successful attempt.

## Using it for your own routing problem

1. **Routes:** edit `data/routes.json` (product description, route ids and descriptions, tie-break rules).
2. **Dataset:** replace `data/routing_dataset.jsonl`, keeping the row schema in [docs/experiment_design.md](docs/experiment_design.md#row-schema) (`id`, `test`, `split`, `variant`, `paraphrase_of`, `text`, `options`, `gold_label`, `acceptable_labels`, `decoy_label`, `case_type`, …).
3. **Hash:** update `dataset_sha256_prefix` in `config/systems.yaml` (`shasum -a 256 data/routing_dataset.jsonl`).
4. **Tests:** update the expected counts in `tests/test_dataset.py` to match your dataset.
5. **Prompts:** review `config/prompts/` and freeze them as `v1` before the first scored call.
6. **Settings:** set repeats, option orders and concurrency in `config/systems.yaml`, and check prices in `config/pricing.json`.

To compare a different LLM, add a runner that subclasses `runners.base.BaseRunner` (implement `_api_call` and `_parse`) and register it in `runners/run_experiment.py`. To call Jev through another provider, add an adapter with the same `decide(context, question, choices) -> JevResult` interface.

## Limitations

- The v1.0 dataset was generated by Claude and reviewed by one person. Every item is `claude_generated`.
- It covers one domain, in English, with short single-turn messages.
- Claude's route scores are *verbalised* (written numbers), not token probabilities.
- Both systems are near the accuracy ceiling on this dataset, so a harder dataset is needed to separate them on accuracy.

See [docs/experiment_design.md](docs/experiment_design.md) for the full protocol and the remaining caveats.

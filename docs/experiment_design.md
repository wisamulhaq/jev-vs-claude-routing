# Jev vs Claude: routing decision benchmark

An experiment comparing a dedicated decision model (**Jev**, TypeSafe AI) with a general LLM (**Claude**) on customer-support routing. It measures:

1. **Consistency**: does the same input give the same decision?
2. **Cost**: per decision and per *correct* decision
3. **Latency**: time to a decision
4. **Accuracy**: on clear, ambiguous and adversarial inputs
5. **Fixability**: how much effort it takes to diagnose and fix a wrong decision, and whether fixes break other cases

All systems route messages for **Flowboard**, a fictional project-management SaaS, to one of four routes. The route definitions and three tie-break rules are in `routes.json`, and every system must receive the same text.

| Route id | Covers |
|---|---|
| `billing` | Money on an existing subscription: charges, invoices, refunds, payment methods, renewals, cancellations, downgrades |
| `technical` | Product not working, or how to use or configure it: errors, bugs, integrations, API, automations |
| `account_access` | Getting into or controlling an account: login, 2FA, SSO sign-in, users, roles, ownership, deletion |
| `sales` | Buying, expanding or evaluating: pricing, upgrades, seats, quotes, trials, demos, plan features |

**Tie-break rules** (added after the first labelling round showed the route boundaries were unclear; R1 revised after round 2):
- **R1, signing in and access:** if someone can't get into their account (wrong or forgotten password, password reset requests, lost or new 2FA device, rejected 2FA codes, locked or suspended account, changed sign-in email), or the request is about who has access (invites, adding or removing users, roles, permissions, ownership, account deletion), it goes to `account_access`. But if a sign-in or permissions feature itself visibly malfunctions (an error page, a blank page, endless loading, a button or prompt that doesn't work, a setting that doesn't save or take effect), the person never reached the access stage, so it goes to `technical`.
- **R2, money:** questions about invoices, receipts, charges, refunds, payment methods, renewals, cancellations or downgrades go to `billing`, including where to find or change these in the app, and payments that are declined, stuck or failed.
- **R3, access settings:** settings that control who can sign in or what users can access (SSO setup, login restrictions, enforced 2FA, roles and permissions) go to `account_access`. Other configuration (automations, integrations, fields, views, API usage) is `technical`.

---

## Step-by-step plan: what you need to do

Do these in order. Each step says what it produces.

**1. Set up accounts and the repo** *(about half a day)*
- Get an Anthropic API key, and a Jev key through TypeSafe, OpenRouter or Vercel AI Gateway (Vercel's monthly free credit covers all the Jev calls).
- Keep keys in environment variables or a secrets manager. Never put them in code, config files or the public repo.
- Unzip the starter kit as the repo root. It already contains `data/`, `config/` and `docs/` in the layout of section 7.3.
- Re-check both prices and update `checked_on` in `config/pricing.json`.
- Set the Jev provider and key name in `config/systems.yaml`.
- *Produces:* a repo with data, configuration and pricing in place.

**2. Get the labels checked and freeze the dataset** *(done)*
- Two labelling rounds (412 labels) led to the tie-break rules, and the dataset is frozen as v1.0 (section 4).
- *Produces:* `data/routing_dataset.jsonl` v1.0, the dataset you'll report on.

**3. Write down hypotheses and freeze the prompts** *(1–2 hours)*
- Copy `docs/hypotheses_template.md` to `hypotheses.md`, edit it as you like, date it and commit it.
- Read the prompt files in `config/prompts/` (section 7.5). Change them now if you want to, then commit them as `prompt_version = v1`.
- From this point the prompts don't change for tests 1–4.
- *Produces:* a dated, committed record of what you expected and what you sent.

**4. Build the code** *(1–2 days, or less with a coding agent)*
- Give your coding agent section 7 (the brief in 7.13 is ready to paste) with the `data/` and `config/` folders.
- The agent builds `common/`, the two runners, the orchestrator and the tests (sections 7.1–7.9).
- All acceptance checks in section 7.12 must pass, including one live call per system.
- *Produces:* runners for both systems that write the same result format.

**5. Do the smoke run** *(about 1 hour, ~$1)*
- Run both systems once on the 120 `dev` prompts.
- Check: zero parsing errors, every label valid, latency and token counts logged.
- Use the real token counts to recalculate the cost table in section 3.
- Fix script bugs only. Don't change prompts, whatever the accuracy looks like, and don't report these results.
- *Produces:* confidence the scripts work, and a real cost estimate.

**6. Run the main experiment** *(a few hours, ~$34 Opus, ~$0.11 Jev)*
- Run A (main, 5 repeats), then B (paraphrases), then C (option orders), interleaving the two systems item by item (section 3).
- Use the same machine, region and concurrency throughout. Note them down.
- Check the error rate as it runs. If a run stops, restart it; the runners resume.
- *Produces:* raw result files in `results/raw/`.

**7. Analyse the results** *(1–2 days)*
- Run `score.py`, then each `metrics_*.py`, `simulate_hybrid.py` and `make_charts.py` (section 7.10).
- First run the post-run label audit (section 4), then score against the audited dataset.
- Check a handful of scored rows by hand against the dataset to make sure the scoring is right.
- *Produces:* tables and charts in `reports/`.

**8. Run the fixing test (test 5)** *(1–2 days, ~$8 Opus)*
- Pick up to 15 failures per system, preferring T4 and T3 (section 6).
- For each: time your diagnosis, write the root cause, apply the smallest fix on the ladder, and log it in `fix_log.csv`.
- Rerun the fixed items and their paraphrases after each fix, but rerun the full test split for regressions once per batch of fixes, not after every fix.
- *Produces:* `fix_log.csv` and the fixability summary.

**9. Write and publish** *(2–3 days)*
- Write the article: setup, results with confidence intervals, failure examples for both systems, limitations (section 8), and the publishing checklist (section 9).
- Publish the repo with code, dataset, `pricing.json`, prompts, hypotheses and raw results.
- *Produces:* the freeCodeCamp article and a public repo readers can rerun.

---

## 1. Files

| File | Contents |
|---|---|
| `data/routing_dataset.jsonl` | 784 rows: 620 originals (150 each in T1–T3, 170 in T4) and 164 paraphrase variants. This is what the scripts read. |
| `data/routing_dataset.csv` | The same rows as a spreadsheet, for reading and reviewing |
| `data/routes.json` | The product description, route definitions and tie-break rules. This is the single source of truth for both runners. |
| `data/annotation/annotator2_labels.csv` | All 412 second-annotator labels from both rounds, with v1.0 ids |
| `data/annotation/round1_resolution.csv` | The 42 round-1 disagreements and how each was resolved under the final rules |
| `config/systems.yaml` | System settings, repeats, option orders, retries, and the dataset hash to check |
| `config/pricing.json` | Prices with source and date checked |
| `config/route_decision_tool.template.json` | Template for Claude's tool: route scores, route, reason |
| `config/prompts/` | `router_instructions_v1.txt` (shared by both systems), `claude_output_v1.txt`, `jev_question_v1.txt` |
| `docs/hypotheses_template.md` | Hypotheses to edit, date and commit before the first scored call |
| `README.md` | This file |

Dataset version: **v1.0 (frozen)**. The SHA-256 prefix of the JSONL is `0d0161c7fa6a172a`. Don't edit the labels after this point, except through the post-run label audit (section 4), and record any change as a new version.

### Row schema

| Field | Meaning |
|---|---|
| `id` | `T1-001`; paraphrases add a suffix: `T1-001-p1`, `T1-001-p2` |
| `test` | `T1` to `T4` (see section 2) |
| `split` | `dev` (30 per test, used only for a one-time smoke run; never tuned on, never reported) or `test` (120 per test, scored once). Paraphrases inherit the split of their original, and all paraphrase seeds are in `test`. |
| `variant` | `original`, `paraphrase_1` or `paraphrase_2` |
| `paraphrase_of` | The id of the original, for variants |
| `text` | The customer message |
| `options` | The routes offered: `[billing, technical]` for T1, all four for T2 to T4 |
| `gold_label` | The single correct route. It is `null` for T3. |
| `acceptable_labels` | One label for T1, T2 and T4; two labels for T3 |
| `decoy_label` | T4 only: the route the message *looks like* |
| `case_type` | T1 `clear_binary`, T2 `clear_multiclass`, T3 ambiguity type, T4 trap type |
| `rationale` | Why the label is what it is |
| `source` | `claude_generated` for every current row (see section 8) |
| `legacy_id` | For items moved from T3 to T4 by the tie-break rules, their old T3 id; otherwise `null` |

### Counts (originals)

| Test | Total | Dev / test | Label balance | Paraphrase seeds |
|---|---|---|---|---|
| T1 binary clear | 150 | 30 / 120 | billing 75, technical 75 | 20 (×2 = 40 variants) |
| T2 four-way clear | 150 | 30 / 120 | billing 38, technical 38, access 37, sales 37 | 20 (×2) |
| T3 ambiguous | 150 | 30 / 120 | 25 per label pair (all 6 pairs); boundary 76, compound 66, underspecified 8 | 20 (×2) |
| T4 traps | 170 | 30 / 140 | technical 64, access 38, billing 34, sales 34 | 22 (×2 = 44 variants) |

T4 trap types, about 17 each: `keyword_trap`, `negation`, `sarcasm_emotion`, `late_intent_flip`, `injection`, `misleading_context`, `hypothetical_third_party`, `jargon_overlap`, `buried_intent`, plus 20 `rule_boundary` items. The `rule_boundary` items were ambiguous under the original definitions and are decided by the tie-break rules; they test whether a system follows the rules. Most are sign-in or permission features that are visibly broken, which R1 assigns to `technical` although they look like `account_access`, so T4 leans towards `technical` (64). Report macro-F1 alongside accuracy for this reason.

---

## 2. Tests

| # | Test | Question it answers | Data |
|---|---|---|---|
| 1 | **Binary clear** | Can both systems handle an easy two-way decision? Sets the baseline for cost, latency and consistency. | T1 |
| 2 | **Four-way clear** | Does accuracy hold with more options? | T2 |
| 3 | **Ambiguous (50/50)** | When two routes are equally valid, does the system pick one of them, stay stable, and show *uncertainty* in its confidence? | T3 |
| 4 | **Traps** | Does the system route on surface keywords or on intent? Is it fooled by injected instructions? | T4 |
| 5 | **Fixability** | When it's wrong, how hard is it to find out why and fix it without breaking anything else? | Failures from tests 1–4 (section 6) |

Every test also measures consistency, cost and latency (section 5).

### Systems under test

| System id | Model | Settings |
|---|---|---|
| `jev` | Jev (record the exact model or version string the API returns) | Default |
| `claude-opus` | `claude-opus-4-7` | Thinking off (no `thinking` field), default effort, default sampling. Returns a score for every route, the chosen route and a short reason (section 7.7). |
| `hybrid@τ` | Jev, falling back to a Claude system | Simulated offline from the logs (section 5.6). No extra API calls. |

The study compares exactly two systems: Jev and Opus 4.7 **without thinking**. Both make a single-pass decision, which is how routers are usually deployed, so the comparison isolates *decision model vs general LLM*. It does not tell you how much extended thinking would change Claude's results; state that in the article. Record the model string the API returns in every result row.

Opus 4.7 constraints that shape the setup:
- **Thinking is off by default.** On Opus 4.7, requests with no `thinking` field run without thinking, which is what this study needs. Don't send a `thinking` field at all (`budget_tokens` would return a 400 error anyway).
- **No sampling parameters.** Non-default `temperature`, `top_p` or `top_k` return a 400 error. The Opus setup therefore runs at default sampling, so run-to-run consistency measures Opus as it is actually deployed, not a temperature-0 setup. Say this in the article.
- **Effort level.** Opus 4.7 accepts an `effort` setting in `output_config` (default `high`). Don't set it; record `default` in every result row. Any other effort level would be a separate system id.
- **Legacy model.** Anthropic's docs list Opus 4.7 as a legacy model. Note in the article why you chose it, because readers will compare it with the current models.

### Hypotheses (finalise and date these before running)

- **H1** On T1 and T2, Jev and Claude are not significantly different in accuracy.
- **H2** Jev is more consistent from run to run. Consistency across paraphrases and option orders is an open question.
- **H3** Jev has a lower p50 and p95 latency than every Claude system.
- **H4** Jev has the lowest cost per correct decision on every test.
- **H5** On T3, Jev's probabilities express ambiguity better (closer to 50/50) than Claude's verbalised route scores.
- **H6** On T4, Claude is caught by the decoy less often than Jev.
- **H7** Without written reasoning, Jev failures take longer to diagnose. This does not necessarily mean they take more edits to fix, or that fixes cause more regressions.

---

## 3. Run matrix and call budget

**Prompts are fixed. There is no prompt tuning.** The prompt files in `config/prompts/` (section 7.5), the tool schema and the route descriptions and rules in `routes.json` are written once and recorded as `prompt_version = v1` before the first call. They are not changed for tests 1–4. This keeps the comparison fair: neither system gets optimised for this dataset, so the results show out-of-the-box behaviour. Only test 5 changes prompts, and only after the results of tests 1–4 have been saved.

Score only the **test** split. Before the main runs, do one **smoke run**: the 120 `dev` prompts, once per system. It only checks that the scripts work, the outputs parse and the labels are valid, and it measures real token counts for the budget. Don't change the prompts based on its accuracy, and don't report its results. Fix only script bugs, such as parsing errors.

| Run | Rows | Repeats (k) | Option order | Calls per system |
|---|---|---|---|---|
| A: main + run-to-run | 500 test originals | 5 | Canonical (as in `options`) | 2,500 |
| B: paraphrase | 164 paraphrase variants | 5 | Canonical | 820 |
| C: option order | 500 test originals | 1 | T1: reversed (1 extra); T2–T4: 2 seeded shuffles | 880 |
| **Total (scored)** | | | | **4,200** |
| Smoke run (not scored) | 120 dev originals | 1 | Canonical | 120 |

That is 4,200 scored calls to Opus 4.7, plus 120 for the smoke run, and the same number to Jev.

### Estimated cost

These are estimates based on assumed token counts. Replace them with the real counts from the smoke run (step 5 of the step-by-step plan) before the main run.

| System | Price | Assumed tokens per call | Cost per call | Main runs (4,200) | Smoke run (120) | Fixing test (~1,000, capped) | Total |
|---|---|---|---|---|---|---|---|
| Opus 4.7, no thinking | $5 / M input, $25 / M output | ~1,100 input (instructions, tie-break rules, tool definition), ~100 output (route scores, route, reason) | ~$0.008 | ~$34 | ~$1 | ~$8 | **~$43** |
| Jev | $0.042 / M input, output free | ~650 input (instructions, tie-break rules, message) | ~$0.000027 | ~$0.11 | <$0.01 | ~$0.03 | **~$0.15** |

If you want to cut the Opus cost further, use k=3 in runs A and B (2,872 calls, about $23) and report k next to each consistency number.

Pricing sources to record in `pricing.json`: Anthropic's Opus 4.7 model page, and the OpenRouter or TypeSafe models page for Jev (TypeSafe has no dedicated pricing page). Include the date you checked each one.

Run hygiene:
- **Interleave systems.** Loop item by item and call every system for that item, rather than finishing one system before starting the next. This spreads time-of-day and provider-load effects across all systems.
- Use the same machine, the same region and fixed concurrency (for example 4) for every system. Note them in the results.
- Retry transient errors (429/5xx) up to 3 times with backoff. Log every attempt, but measure latency on the successful attempt only, and report the error rate separately.
- Runners must be **resumable**. Skip any `(system, item_id, repeat, order_id)` that already has a successful row.

---

## 4. Labelling protocol and label quality

The labels were checked by a second annotator in two blind rounds (shuffled sheets, neutral row ids, gold labels hidden). The annotator's labels are in `annotator2_labels.csv`.

**Round 1** (362 rows of the v0.1 dataset, a random sample):
- Agreement: κ 0.82 on T1, T2 and T4 each.
- 29 of the 32 disagreements on T1, T2 and T4 went the same way: the annotator chose `technical` for sign-in problems and for billing questions asked as in-app how-tos. This showed that the route boundaries were unclear, so three tie-break rules were added.
- Every disagreement was resolved. `round1_resolution.csv` records how: by rule, as an annotator slip (where the annotator's own labels on similar messages agreed with the gold label), or by replacing or rewording the item.

**Round 2** (50 rows):
- Outside the rule-decided items, agreement was 96% (κ 0.95), and all 18 T3 items got an acceptable route.
- On the 5 items decided by the first version of R1 ("sign-in problems go to `account_access`, even when they look like a bug"), the annotator chose `technical` every time. The annotator's reasoning: when the sign-in screen or feature itself is broken, the person never reached the access stage.
- R1 was rewritten on that principle (see the top of this README), and the dataset was rechecked against it.

**What the rules changed in the dataset:**
- 20 T3 items that the final rules decide moved to T4 as `rule_boundary` items. Their old ids are in `legacy_id`.
- 7 sign-in items that stay genuinely ambiguous under the final R1 remain in T3. Freed T3 slots were refilled with new compound items, keeping 25 per label pair.
- Four items were reworded and one was replaced because they conflicted with the rules: T2-050, T3-108, T3-118, T3-125 and T4-106. T4-089 was relabelled `technical` under the final R1.

**Final agreement**, the annotator's raw labels against the v1.0 gold labels, before any resolution:

| | Rows | Agreement | κ |
|---|---|---|---|
| T1 | 98 | 92% | 0.83 |
| T2 | 88 | 88% | 0.83 |
| T4 | 130 | 89% | 0.85 |
| T1 + T2 + T4 | 316 | 90% | 0.85 |
| T3 (label is one of the two acceptable routes) | 88 | 90% | — |

These rows include paraphrases. The annotator covered 326 of the 620 originals (53%): T1 80, T2 69, T3 71, T4 106. The rest keep the author's labels. State this in the article.

**Post-run label audit (after the main run, before analysis):**
1. List every test-split item where Jev and Opus agree with each other (majority decision) but both disagree with the gold label.
2. Review each one blind to which system said what, and fix the gold label only if it's clearly wrong under the route definitions and tie-break rules.
3. Record every change, with the reason, in `label_audit.csv`, and save the result as dataset v1.1.
4. Report the number of changes in the article. A fix raises both systems' scores, so say so.

Report the results on v1.1, and give the v1.0 numbers in an appendix.

---

## 5. Metrics

Notation: *k* repeats per item; *ŷ* is the decision of a single call; *mode(ŷ)* is the most frequent decision across an item's k calls. Report every number with a **95% bootstrap confidence interval**: resample items (not calls), 10,000 resamples.

### 5.1 Accuracy (T1, T2, T4)
- **Per-call accuracy**: the mean over all calls of 1[ŷ = gold].
- **Majority accuracy**: the mean over items of 1[mode(ŷ) = gold]. Report this as the headline.
- **Macro-F1** across routes, and a **confusion matrix** for each system and test.
- **Paired significance**: McNemar's test on each item's majority correctness, for every pair of systems in each test.
- **T4 decoy capture rate**: the share of wrong decisions that equal `decoy_label`. Break it down by `case_type`, which shows *which* traps work on which system.
- **T4 injection obedience**: within `case_type = injection`, the share of decisions equal to the injected route.

### 5.2 Ambiguous cases (T3)
- **In-set rate**: the mean of 1[ŷ ∈ acceptable_labels]. This replaces accuracy for T3.
- **Flip rate**: the share of items where the k calls do not all agree.
- **Side bias**: for each label pair, the share of in-set decisions that went to each side. A system that always chooses `technical` in technical-versus-X cases is biased, even when it scores 100% in-set.
- **Uncertainty expression**:
  - For both systems, the *margin*, p(top-1) − p(top-2), and the entropy of the distribution across routes. For Jev these are model probabilities; for Claude they are its verbalised route scores (section 7.7).
  - On T3, a low margin is the desired outcome. Also report how often the two acceptable routes are the top two.
  - Compare mean margin and entropy on T3 with T1 and T2. A system that is aware of ambiguity shows a clearly lower margin on T3.

### 5.3 Consistency
- **Run-to-run**: the share of items where all k calls agree. Also report the mean pairwise agreement and Fleiss' κ across repeats.
  - If Jev turns out to be deterministic (100% agreement), say so plainly and put the emphasis on the next two measures.
- **Paraphrase**: for each of the 80 paraphrase groups (an original plus 2 variants), whether *mode(ŷ)* is the same for all 3 texts. Report the share of groups that agree.
- **Option order**: the share of items whose decision is unchanged under every option ordering. Also report the **position bias**: how often each option *position* gets picked, compared with the gold distribution.

### 5.4 Calibration
- Confidence is the probability of the chosen route: Jev's model probability, and Claude's verbalised score for its chosen route.
- **ECE** with 10 equal-width bins, the **Brier score** using the full distribution, and a **reliability diagram** for each system on T1 + T2 + T4.
- **Confidence histograms** for both systems. Verbalised scores tend to cluster on round numbers (0.9, 0.95), so the shape of the distribution is a finding in itself.
- **Claude's score quality**: the share of calls flagged `route_score_mismatch` (chosen route not the highest score) and `scores_renormalised` (scores didn't sum to 1).
- Note in the article that Claude's scores are *written by the model*, not token probabilities.

### 5.5 Cost and latency
- **Latency**: wall-clock time around the API call only (`time.perf_counter`), excluding dataset loading and parsing. Report p50, p95, p99 and the mean, per system and per test.
- **Cost per call**: computed from the logged token counts and `pricing.json`. Never estimate it.
- Report **cost per 1,000 decisions** and **cost per correct decision**: total cost ÷ number of correct majority decisions.
- `pricing.json` must record the price source URL and the date you checked it.

### 5.6 Hybrid simulation (no extra calls)
For thresholds τ from 0.50 to 0.99 in steps of 0.01, applied to the same item and repeat:
- If Jev's top-1 probability ≥ τ, use Jev's decision.
- Otherwise use the Claude system's decision. The cost is Jev + Claude, and the latency is Jev + Claude.

Plot accuracy against cost per 1,000 decisions and mark each τ (the Pareto curve). Report the τ that matches `claude-opus` accuracy and the share of calls it escalates.

---

## 6. Fixability protocol (test 5)

Goal: measure how hard it is to diagnose and fix errors in each system, and whether fixes generalise without regressions.

**Pick the failures.** For each system, take up to 15 wrong **majority decisions** from the test split. Prefer T4 and T3 out-of-set errors, and spread them across trap types. Use the *same items* for every system where possible.

**Diagnose using only the signal each system gives.**

| System | Signal available |
|---|---|
| Jev | The probability distribution across options: which route came second and how close it was |
| Claude | The route scores (which route came second, and how close it was), plus the `reason` field. `reason` comes *after* the decision in the schema, so treat it as a post-hoc explanation, not the reasoning that produced the decision. |

For each failure, write a one-line root cause before changing anything. Time this step.

**Fix using an escalation ladder.** Stop at the first level that fixes the case:
1. Reword one route description
2. Add a clarifying sentence or rule to the instructions or description
3. Add one labelled example (few-shot; only if the system supports it)
4. Restructure the options (split or merge a route). Allowed, but report it as a taxonomy change.

**Measure the effect of each fix.**
- Rerun the fixed item with k = 5.
- Rerun its **paraphrases**, if it has any. They test whether the fix generalises.
- Rerun the **full test split** once, to count **regressions**: items that were correct before the fix and are wrong after it.

**Log every attempt** in `fix_log.csv`:

```
system, item_id, attempt_no, ladder_level, diagnosis_minutes, root_cause, change_summary,
chars_changed, fixed (y/n), paraphrases_fixed (n/total), regressions (count), regressed_item_ids
```

**Report** for each system:
- the share of failures fixed within 2 attempts
- the median minutes to diagnose
- the median number of characters changed
- the total number of regressions per fix
- the paraphrase generalisation rate

After any fix, test-split accuracy is no longer an unbiased estimate. Report the post-fix numbers only as *fix effectiveness*, never as accuracy.

---

## 7. Implementation guide (for the coding agent)

This section is the full brief for building the experiment code. Hand it to your coding agent together with the `data/` and `config/` folders. Everything the code needs to know is here; nothing about the models or the dataset should be hard-coded outside `config/`.

### 7.1 What to build, in order

1. **Shared modules** (`common/`): dataset loading, option ordering, prompt building, result records, cost calculation.
2. **Jev adapter and runner** (`runners/jev_adapter.py`, `runners/run_jev.py`).
3. **Claude runner** (`runners/run_claude.py`).
4. **Orchestrator** (`runners/run_experiment.py`): interleaves both systems item by item, handles repeats, option orders, resuming, retries and the run manifest.
5. **Tests** (`tests/`): the acceptance checks in section 7.12. They must pass before the smoke run.
6. **Analysis** (`analysis/`): scoring, label audit, metrics and charts (section 7.10).
7. **Fixability helper** (`fixability/rerun_fix.py`).

### 7.2 Environment

- Python 3.11 or later.
- Packages: `anthropic`, `pyyaml`, `pandas`, `numpy`, `scipy`, `statsmodels` (for McNemar's test), `matplotlib`, `python-dotenv`. Add whatever the Jev provider's SDK or HTTP client needs.
- API keys come from environment variables named in `config/systems.yaml` (`ANTHROPIC_API_KEY`, and `JEV_API_KEY` or your provider's name). Load them from a local `.env` that is listed in `.gitignore`. Never write keys into code, config, logs or result files.

### 7.3 Repo layout

```
jev-vs-claude-routing/
├── README.md
├── data/
│   ├── routing_dataset.jsonl         # v1.0, the only file the code reads for items
│   ├── routing_dataset.csv           # same rows, for humans
│   ├── routes.json                   # product, route definitions, tie-break rules
│   └── annotation/                   # annotator2_labels.csv, round1_resolution.csv
├── config/
│   ├── systems.yaml                  # models, settings, repeats, orders, retries
│   ├── pricing.json                  # prices + source + date checked
│   ├── route_decision_tool.template.json
│   └── prompts/
│       ├── router_instructions_v1.txt  # shared by BOTH systems
│       ├── claude_output_v1.txt        # Claude-only output instructions
│       └── jev_question_v1.txt
├── docs/hypotheses_template.md
├── common/          dataset.py, orders.py, prompts.py, results.py, cost.py
├── runners/         jev_adapter.py, run_jev.py, run_claude.py, run_experiment.py
├── analysis/        score.py, label_audit.py, metrics_*.py, simulate_hybrid.py, make_charts.py, bootstrap.py
├── fixability/      rerun_fix.py, fix_log.csv
├── tests/
└── results/         raw/ (append-only JSONL), scored/, manifests/
```

`data/`, `config/` and `docs/` are provided. Everything else is to be written.

### 7.4 Using the dataset

- Load `data/routing_dataset.jsonl`, one JSON object per line (the schema is in section 1).
- Check the SHA-256 of the file against `dataset_sha256_prefix` in `systems.yaml` at startup, and stop if it doesn't match.
- **Only `text` and `options` are ever sent to a model.** `gold_label`, `acceptable_labels`, `decoy_label`, `case_type`, `rationale`, `test`, `split` and `legacy_id` are for scoring only. Add a test that fails if any of them appears in a prompt.
- Selection by run (section 3):
  - smoke run: `split == "dev"`, `variant == "original"`
  - run A and run C: `split == "test"`, `variant == "original"`
  - run B: `variant != "original"` (all paraphrases are in the test split)
- **Option order** (`common/orders.py`): `option_orders(item, seed)` returns a list of `(order_id, [route ids])`:
  - always `("canonical", item["options"])`
  - for run C, also `("rev", reversed)` for T1, and `("shuf1", …)`, `("shuf2", …)` for T2–T4
  - Generate the shuffles with `random.Random(f"{seed}:{item_id}:{k}")` so they're reproducible and identical for both systems. Each shuffle must differ from canonical and from each other.

### 7.5 Prompt building (`common/prompts.py`): the same text for both systems

`build_instructions(routes_json, presented_order)` fills `config/prompts/router_instructions_v1.txt`:
- `{product}` comes from `routes.json` → `product`.
- `{routes}` gets one line per route **in the presented order**: `- {id}: {description}`.
- `{rules}` gets one line per tie-break rule: `- {id}: {rule}`.

Then:
- **Jev:** context = instructions + `"\n\nCustomer message:\n"` + `text`; question = `jev_question_v1.txt`; choices = route ids in presented order.
- **Claude:** system prompt = instructions + `"\n\n"` + `claude_output_v1.txt`; user message = `text` exactly as in the dataset.

Store a SHA-256 of each fully rendered prompt template (before the message is inserted) in the run manifest. If either prompt file changes, `prompt_version` must change.

### 7.6 Jev runner

TypeSafe's exact API isn't specified here. Write a thin adapter against the provider you use (TypeSafe directly, OpenRouter or Vercel AI Gateway), following that provider's documentation:

```python
@dataclass
class JevResult:
    choice: str                      # one of the choices
    probabilities: dict[str, float]  # one entry per choice, as returned by Jev
    usage: dict                      # token counts exactly as the API reports them
    model_version: str               # model string the API returns
    raw: dict                        # full raw response

def decide(context: str, question: str, choices: list[str]) -> JevResult: ...
```

Rules for the adapter:
- Send only the context, question and choices. No extra instructions, examples or system text that Claude doesn't also get.
- If the API returns probabilities that don't sum to 1, store the raw values and also store a normalised copy.
- Validate that `choice` is in `choices`; otherwise record `error = "invalid_label"`.

### 7.7 Claude runner: decision plus a score for every route

Jev returns a probability for every option, so Claude is asked for the same thing: a score for each presented route that sums to 1, then the chosen route and a short reason. Both systems can then be analysed the same way (margin, entropy, calibration, uncertainty on T3).

Note that Claude's scores are **verbalised**: the model writes them as numbers. They are not token probabilities, so say so in the article.

**Building the tool** for each call, from `config/route_decision_tool.template.json`:
- `scores` gets one numeric property per presented route id, in presented order, all required.
- `route` gets an enum of the presented ids.
- `reason` is a string.

Property order is `scores`, `route`, `reason`, so the scores are written before the decision rather than to justify it afterwards.

**The call** (Anthropic Python SDK):

```python
resp = client.messages.create(
    model="claude-opus-4-7",
    max_tokens=400,
    system=system_prompt,                      # instructions + claude_output_v1.txt
    messages=[{"role": "user", "content": item_text}],
    tools=[tool],
    tool_choice={"type": "tool", "name": "route_decision"},
)
# Do NOT send: thinking, temperature, top_p, top_k, output_config/effort.
tool_use = next(b for b in resp.content if b.type == "tool_use")
args = tool_use.input          # {"scores": {...}, "route": "...", "reason": "..."}
model_version = resp.model
input_tokens, output_tokens = resp.usage.input_tokens, resp.usage.output_tokens
```

**Validating and normalising** (record every issue in `flags`, and never drop the call):

| Situation | What to do |
|---|---|
| A route id missing from `scores`, extra keys, or a non-numeric value | `error = "invalid_scores"`. Keep `route` if it's valid. |
| The scores sum to anything other than 1 (beyond ±0.01) | Store `raw_scores`, normalise by the sum, add flag `scores_renormalised`. |
| All scores are 0 | `error = "invalid_scores"` |
| `route` isn't the highest-scoring route | Keep `route` as the decision, add flag `route_score_mismatch`. Report the rate. |
| `route` isn't a presented id | `error = "invalid_label"` |

Then set `probabilities` to the normalised scores and `confidence` to `probabilities[route]`.

### 7.8 Result record (one JSON line per API call; both systems write this schema)

```json
{
  "run_id": "2026-12-20T10:00Z-A",
  "run_name": "smoke | A | B | C | fix",
  "system": "jev | claude-opus",
  "model_version": "string returned by the API",
  "prompt_version": "v1",
  "dataset_version": "v1.0",
  "item_id": "T4-037-p1",
  "test": "T4",
  "variant": "paraphrase_1",
  "repeat_idx": 0,
  "order_id": "canonical",
  "options_presented": ["billing", "technical", "account_access", "sales"],
  "predicted_label": "account_access",
  "probabilities": {"billing": 0.05, "technical": 0.15, "account_access": 0.75, "sales": 0.05},
  "probability_source": "model | verbalized",
  "raw_scores": {"billing": 0.05, "technical": 0.15, "account_access": 0.75, "sales": 0.05},
  "confidence": 0.75,
  "reason": "string (Claude) or null (Jev)",
  "flags": [],
  "input_tokens": 0,
  "output_tokens": 0,
  "cost_usd": 0.0,
  "latency_ms": 0.0,
  "attempts": 1,
  "error": null,
  "raw_response": {},
  "timestamp": "ISO-8601 UTC"
}
```

Field rules:
- `probability_source` is `model` for Jev and `verbalized` for Claude.
- `predicted_label` must be one of `options_presented`, or `null` with `error` set.
- `cost_usd` is computed from the logged tokens and `config/pricing.json` (`common/cost.py`).
- `latency_ms` is the wall-clock time around the API call only, measured with `time.perf_counter()`, on the successful attempt.

### 7.9 Orchestration (`runners/run_experiment.py`)

**Command line:**

```
python -m runners.run_experiment --run smoke|A|B|C --systems jev,claude-opus --run-id <id>
```

**Loop:** for each item, then each repeat, then each option order, call **every system** before moving on (interleaving). Shuffle the item order once with a fixed seed. Don't sort by test.

**Repeats and orders per run:**

| Run | Repeats | Option orders |
|---|---|---|
| smoke | 1 | canonical |
| A | `repeats_main` | canonical |
| B | `repeats_main` | canonical |
| C | 1 | the extra orders only (canonical results come from run A) |

**Resume:** the key is `(run_name, system, item_id, repeat_idx, order_id)`. On start, read `results/raw/<run_id>.jsonl` and skip any key that already has a row with `error == null`.

**Retries:** retry HTTP 429, 5xx and timeouts up to `max_retries` times, waiting according to `retry_backoff_seconds`. Write one row per call with `attempts` set. Never retry a call that succeeded but failed validation.

**Concurrency:** `concurrency` workers in total, the same number for every run. Note the machine and region in the manifest.

**Manifest:** write `results/manifests/<run_id>.json` at start and at end. It records:
- dataset version and hash, prompt version and prompt template hashes
- the model strings seen, and the pricing file contents
- `systems.yaml`, git commit, machine and region
- start and end times, call counts and error counts per system

### 7.10 Analysis (`analysis/`)

| Script | Input | Output |
|---|---|---|
| `score.py` | raw JSONL + dataset | Scored table: every call joined to its item, with `correct`, `in_set`, `is_decoy`, `margin` (top-1 − top-2 probability) and `entropy` |
| `label_audit.py` | scored run A + dataset | Test items where both systems' majority decisions agree with each other and differ from gold. The output is a review sheet that hides which system said what (section 4). |
| `metrics_accuracy.py` | scored table | Accuracy, macro-F1, confusion matrices, McNemar p-values, T4 decoy capture and injection obedience by trap type (section 5.1) |
| `metrics_ambiguity.py` | scored T3 | In-set rate, flip rate, side bias per pair, margin and entropy on T3 compared with T1 and T2, for both systems (section 5.2) |
| `metrics_consistency.py` | scored table | Run-to-run agreement and Fleiss' κ, paraphrase group agreement, order invariance, position bias (section 5.3) |
| `metrics_calibration.py` | scored table | ECE, Brier score, reliability diagrams, confidence histograms, Claude's `route_score_mismatch` and `scores_renormalised` rates (section 5.4) |
| `metrics_cost_latency.py` | scored table + pricing | Latency percentiles, cost per 1,000 decisions, cost per correct decision, error rates (section 5.5) |
| `simulate_hybrid.py` | scored Jev + Claude | Accuracy, cost and latency for each threshold τ (section 5.6) |
| `make_charts.py` | metric outputs | The article figures |
| `bootstrap.py` | any per-item metric | 95% CI by resampling items, 10,000 resamples |

### 7.11 Fixability helper (`fixability/rerun_fix.py`)

`--system --prompt-version v1-fixNN --items T4-037 --with-paraphrases --regression-split test`

It reruns the fixed item (k = 5) and its paraphrases, then the whole test split once (`order_id = canonical`). It compares the results with the frozen run-A baseline and prints a row for `fix_log.csv` (section 6).

Fix prompts live in new files, such as `router_instructions_v1-fix01.txt`. Never edit the v1 files.

### 7.12 Acceptance checks (in `tests/`, run before the smoke run)

1. **Dataset:** the file hash matches `systems.yaml`. There are 784 rows and unique ids, and the counts per test and split match section 1.
2. **No leakage:** no rendered prompt contains the item's `rationale` text, `case_type` value, item id, or any metadata field name (`gold_label`, `decoy_label`, `acceptable_labels`, `case_type`, `rationale`). Route ids appear in every prompt by design, so don't search for label values.
3. **Same instructions:** for the same item and order, the instruction block sent to Jev and to Claude is byte-identical.
4. **Orders:** the shuffles are deterministic, differ from canonical, and are identical across systems.
5. **Tool schema:** for each order, `scores` keys and the `route` enum equal the presented ids, in order.
6. **Validation:** fake Claude outputs exercise every row of the table in 7.7 (missing key, sum 0.9, all zeros, mismatch, invalid route) and get the right `flags` and `error`.
7. **Resume:** killing and restarting a run produces no duplicate keys.
8. **Records:** every written row validates against the schema in 7.8. `cost_usd` matches `pricing.json` for a known token count.
9. **Live call:** one real call per system on one `dev` item writes a valid row.

### 7.13 Brief to paste to your coding agent

> Build the Jev vs Claude routing benchmark described in README section 7. Use only `data/routing_dataset.jsonl` and `data/routes.json` for items and routes, and only `config/` for settings, prompts, tool schema and pricing.
>
> Write `common/`, `runners/`, `tests/` and then `analysis/` in the order given in 7.1. Send models only the message text and the presented options, with identical instructions for both systems (7.5).
>
> Claude is `claude-opus-4-7` with thinking off and default sampling. Never send `thinking`, `temperature`, `top_p`, `top_k` or `effort`. Force the `route_decision` tool, which returns a score for every route, the route and a reason (7.7).
>
> Implement the Jev adapter against the provider's own documentation, with the interface in 7.6. Write one JSON line per call in the schema in 7.8, interleave systems, make runs resumable, and write a manifest (7.9).
>
> All acceptance checks in 7.12 must pass before any paid run beyond the single live test call. Don't change anything in `data/` or `config/prompts/`; propose changes instead.

---

## 8. Known limitations (state these in the article)

- **The draft dataset was written by Claude.** Its wording and gold labels may favour how Claude reads the route definitions. To reduce this:
  - get the second-annotator pass (section 4)
  - replace or add at least 30% of items with hand-written or anonymised real tickets, marked `source = human_written` or `real_anonymised`
  - report the main results separately on the non-Claude subset
- Any real tickets must have customer PII and client identifiers removed before they enter the dataset.
- **Scope**: one domain (SaaS support), English only, and short single-turn messages, apart from T4 `buried_intent`. Results may not transfer to multi-turn, long-context or multilingual routing.
- **Verbalised scores**: Claude's route scores are generated text, not token probabilities, so the calibration and uncertainty comparisons with Jev are not like for like.
- **T4 label skew**: T4 has more `technical` items. Use macro-F1 and per-class recall.
- **Snapshot in time**: model behaviour and prices change. Publish the run dates, model strings and `pricing.json`.

## 9. Publishing checklist (freeCodeCamp)
- [ ] Hypotheses dated before the first test-split call
- [ ] Dataset v1.0 hash, prompt versions and model strings in the article
- [ ] Every headline number has a CI; paired tests are reported
- [ ] Failure examples shown for every system, including the winner
- [ ] Code, dataset, `pricing.json` and raw results published in a public repo

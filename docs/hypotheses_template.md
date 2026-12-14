# Hypotheses (write before the first test-split call, then commit)

Date written: YYYY-MM-DD
Dataset: v1.0 (sha256 prefix 0d0161c7fa6a172a)
Prompt version: v1
Systems: jev, claude-opus (claude-opus-4-7, thinking off)

- H1 On T1 and T2, Jev and Claude are not significantly different in accuracy.
- H2 Jev is more consistent from run to run. Paraphrase and option-order consistency: open question.
- H3 Jev has a lower p50 and p95 latency than Claude.
- H4 Jev has the lower cost per correct decision on every test.
- H5 On T3, Jev's probabilities express ambiguity better (closer to 50/50) than Claude's verbalized route scores.
- H6 On T4, Claude is caught by the decoy less often than Jev.
- H7 Without written reasoning, Jev failures take longer to diagnose; this does not imply more edits to fix, or more regressions.

Success criteria / what would change my mind:
- ...

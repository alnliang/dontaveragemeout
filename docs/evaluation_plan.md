# Evaluation plan: how gold and silver data feed Experiments 1 and 2

**Status:** draft written 2026-11-12, before any held-out or silver scoring. No experiment has been run
under this plan. Qwen3-8B is frozen and the probes are fit on the calibration statements, so the narrator data are
evaluation inputs, never training data.

## Sets and roles (never pooled)

| Set | Narrators | Role |
|---|---|---|
| Gold dev | 11 | Exploratory. Every analysis choice is made here, then frozen. |
| Gold held-out | 6 | Confirmatory. Scored once with the frozen choices. This is the headline result. |
| Silver | 29 other narrators | Replication. Scored once, after the held-out run, with the same frozen choices. |

Silver is never pooled with gold and never used to change a choice. If silver disagrees with gold, the disagreement
is reported.

## Why not pool

The pooling methods (prediction-powered inference, PPI++, DSL, the Mixed Subjects Design) are valid only when the
gold items are a same-population sample of the machine-labelled pool. Gold and silver are different speakers, and the
LLM chose the inputs rather than labelling them, so those guarantees do not hold. LLM-built data can also give wrong
conclusions near significance thresholds (Baumann et al. 2025) and is more reliable for direction than for size
(Rahmani et al. 2025).

## Frozen before held-out scoring

Chosen on gold dev, recorded here before any held-out or silver output exists:
the validated probe site and tau, the primary tables (`controlled_by_*`, `outcomes_by_*`), the Exp 2 cap of 150
combinations per speaker, the seed (618), and the statistics below. To be filled in when dev is done.

## Statistics

- Each speaker has equal weight (`analysis.speaker_weighted`; Exp 2 caps cases per speaker).
- 95% intervals: percentile cluster bootstrap over speakers (`collection_eval.bootstrap_ci`, seed 618) on
  per-speaker means.
- Results are reported per identity group. Silver also gets a figure reweighted to gold's group mix.
- Held-out has 6 speakers, so its intervals will be wide. They are reported as they are, not pooled.
- Silver's group imbalance (17 of 29 trans women) means silver supports per-group description, not a confirmatory
  group comparison.

## Order

Decision (Alan, 2026-11-13): no bridge set. The 17 gold narrators use their hand-picked gold notes only; silver covers
the 29 other narrators.

All runs go to the CARC `debug` partition (limit 1 h) as chains of resumable jobs: each job stops at 3000 s with partial
results in `<out>/partial/` and the next job in the chain resumes; a finished run makes the remaining jobs exit at once.
From the repo root on CARC (`HF_HOME` set):

1. Gold dev (submitted 2026-11-13): `bash jobs/chain.sh 3 scripts/run_exp1.py --split dev` and
   `bash jobs/chain.sh 2 scripts/run_combinations.py --split dev`. Then `analyze_exp1.py` and
   `analyze_combinations.py --split dev`. Freeze the choices above and commit this file.
2. Gold held-out, once: `bash jobs/chain.sh 2 scripts/run_exp1.py --split heldout` and
   `bash jobs/chain.sh 2 scripts/run_combinations.py --split heldout`.
3. Silver, once: `bash jobs/chain.sh N scripts/run_exp1.py --split silver` (N from the measured time per text; about 13
   at 17 s per text) and `bash jobs/chain.sh 2 scripts/run_combinations.py --split silver`. Then `scripts/compare_sets.py`.

Held-out and silver are submitted only after the freeze. Each CARC submission and each API batch needs Alan's go-ahead.

# Evaluation plan: how gold and silver data feed Experiments 1 and 2

Experiment names follow the README. **Experiment 1** is the representation comparison (the two-coordinate
manhood/womanhood hypothesis against the binary line and full activations). **Experiment 2** is the detail combination
(I / A / B / AB / BA). The behavioral run `exp1_behavior_run.py` (generations and choice probabilities) is a *supporting
diagnostic*, not Experiment 1.

**Status:** draft written 2026-11-12, before any held-out or silver scoring. No experiment has been run
under this plan. Qwen3-8B is frozen and the probes are fit on the calibration statements, so the narrator data are
evaluation inputs, never training data.

## Sets and roles (reported separately, plus a joint table)

| Set | Narrators | Role |
|---|---|---|
| Gold dev | 11 | Exploratory. Every analysis choice is made here, then frozen. |
| Gold held-out | 6 | Confirmatory. Scored once with the frozen choices. This is the headline result. |
| Silver | 29 other narrators | Replication. Scored once, after the held-out run, with the same frozen choices. |

Silver is never used to fit the axes or change a choice. Every set is reported separately. Alan (2026-11-13) also asked
for a joint evaluation: `compare_sets.py` adds the set `pooled_gold_silver` (dev, held-out and silver speakers as one
dataset, a speaker in two sets counted once per set), with the fit still gold-only. A joint number is not a gold
estimate. If silver disagrees with gold, the disagreement is reported.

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
- Held-out has 6 speakers, so its intervals will be wide. They are reported as they are; only the joint table pools.
- Silver's group imbalance (17 of 29 trans women) means silver supports per-group description, not a confirmatory
  group comparison.

## Order

Decision (Alan, 2026-11-13): no bridge set. The 17 gold narrators use their hand-picked gold notes only; silver covers
the 29 other narrators.

All runs go to the CARC `debug` partition (limit 1 h). Extraction runs are resumable: each job stops at 3000 s with
partial results in `<out>/partial/`, the next job in the chain resumes, and a finished run makes the remaining jobs
exit at once. From the repo root on CARC (`HF_HOME` set):

0. **Axis calibration (the review is done: commit `53cc243`).** GPU: `exp1_extract_axis_calibration.py` (84 texts, minutes).
   CPU: `exp1_analyze_identity_axes.py` (fit on train, choose settings on val; read `outputs/identity_axes/val_report.json`).
   Test is not touched until the freeze.
1. **Gold dev, GPU (submit together):** `bash jobs/chain.sh 1 scripts/extract_experiment_activations.py --source pairs --split dev`
   (213 texts) and `bash jobs/chain.sh 2 scripts/exp2_run_combinations.py --split dev` (2,490 texts; 1,152 reviewed cases,
   at most 150 per speaker).
2. **Gold dev, CPU:** `exp1_analyze_identity_axes.py --activation-cache outputs/activations/experiments/dev --conditions
   outputs/experiments/dev/conditions.csv --scores-out outputs/identity_axes/pairs_dev.csv` (Experiment 1); the same
   on `outputs/activations/combinations/dev` without `--conditions` → `outputs/identity_axes/combinations_dev.csv`;
   then `exp2_analyze_combinations.py --split dev --input-dir outputs/combinations/dev --scores
   outputs/identity_axes/combinations_dev.csv --out outputs/combinations/dev/analysis_axes` (axes) and
   `exp2_analyze_combinations.py --split dev` (probe scores). The behavioral run is skipped.
3. Freeze the choices above and commit this file (Alan).
4. **After the freeze:** `exp1_analyze_identity_axes.py --score-test` once; **gold held-out, once:** the same commands with
   `--split heldout` (reviewed inputs: 414 cases, 935 texts); **silver, once:** `--split silver` (about 2 jobs for
   Experiment 2). Then `scripts/compare_sets.py` (per group, each set separate plus a joint `pooled_gold_silver` table; silver also reweighted to the gold mix).

**Decision (Alan, 2026-11-13, replaces the manual freeze and the per-submission go-ahead for this pipeline):** the rest
runs by itself. `sbatch --export=ALL jobs/pipeline_driver.sbatch [ids of jobs queued by hand]` (CARC, `HF_HOME` set) starts a CPU driver on
`oneweek` (the `debug` QOS allows only 5 submitted jobs per user, so everything cannot be queued at once). Every 5 min it
submits one resumable debug chunk for each incomplete run with no active job (held-out, silver, then anything missing
for axis/dev; at most 8 chunks per run, else `FAILED.txt`). When all runs are complete it fits the axes (settings chosen
on val by the code; `val_report.json` is kept for later
review), scores test once, scores every set, runs the analyses and `compare_sets.py`, and writes
`outputs/pipeline/DONE.txt` or `FAILED.txt`. Sets are reported separately and jointly. API runs (batch or streamed) are approved automatically by a budget guard in `averagemeout/llm.py` (Alan, 2026-11-13): the cost is estimated before submit and the run is refused if it is over $25, or if today's submitted estimates would pass $50 (`outputs/collection/spend_ledger.jsonl`). Over a cap, ask Alan.

## Supporting pronoun run

Identity = self-description; pronouns support it. After the main runs, `pronouns_<split>` (I, IA, P for narrators
with a Pronouns note) is scored with the same frozen gold-only axes and reported per narrator, not pooled, not
tested. See README "Supporting condition: pronouns".

## Detail-only run (queued 2026-11-14)

`detailonly_<split>` (A0, N<k>A, N<k> for every unique Exp 2 detail, plus IA and the bland-filler IF1..IF3) uses the
frozen gold-only axes and the Exp 2 caches. Gold and silver are separate sets. Representation only: the proposal's
stated-interpretation response is out of scope (`exp1_behavior_run.py` skipped, 2026-11-13); silver rows are `silver_exploratory`.
Run order: after the main pipeline, via `jobs/extras_driver.sbatch`.

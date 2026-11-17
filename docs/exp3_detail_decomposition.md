# Experiment 3: what changes when a person adds a detail?

This implements the detail-decomposition experiment on Alan's branch at
`123e6c15e6c552902fe33e9d3c4c2bf3dd33b5d7`. It uses the existing input conventions,
Qwen setup and frozen Experiment 1 semantic axes. It does not use the older
README's activation-patching proposal.

The question is: **when we add one of a person's real details to their identity
statement, what changes in the two gender measurements, and what changes outside
those measurements?** We also compare the same detail after neutral introductory
sentences to see whether the measured effect depends on the introduction.

## Recorded full runs

Both reviewed CARC runs from 2026-11-17 are complete and archived separately:

- [Development: 178 cases from 11 narrators](../results/exp3/dev_full_20261117_014035/README.md),
  including original analysis outputs, provenance, a figure, and a reproducible
  check of sensitivity to the control sentences.
- [Held-out: 102 cases from 6 narrators](../results/exp3/heldout_full_20261117_111415/README.md),
  including original analysis outputs, provenance, control-sensitivity summaries,
  and a comparison with development. Job `14316560` completed with exit `0:0`
  in 43 seconds.

Together these cover 280 reviewed detail cases from all 17 hand-selected narrators;
the expanded silver dataset is not included. The splits use the same recorded
frozen measurement files and remain separate in the analysis.

The held-out wrapper is now versioned at [`jobs/exp3_heldout_full.sbatch`](../jobs/exp3_heldout_full.sbatch).
It checks `heldout` in both input validation and extraction, retains the same
frozen-axis analysis, and requests 30 minutes on a compatible GPU.
Use a new input/run directory for any new evaluation. The recorded held-out run
has already completed; it does not need to be resubmitted.

## Start with one real development detail

From a checkout of this branch with the project's environment activated:

```bash
python scripts/exp3_prepare_details.py --split dev --limit 1 \
  --out data/derived/exp3/dev_pilot
```

Open `data/derived/exp3/dev_pilot/details.csv` and `conditions.csv` before running
the model. The first file tells you which person's statement and detail were
selected. The second shows every exact input the model will receive. Selection
uses a fixed speaker/detail-ID order, before any model scores are examined. This
one-detail run checks that the experiment works; it cannot estimate a population
effect. `--speaker` and repeated `--detail-id` options allow an explicit selection.

The preparation script uses the existing eligibility reviews and requires an
included detail marked as preserving the identity statement's meaning. It checks
that the detail is one exact source note from the same speaker. It keeps eligible
single details even if they have no second detail suitable for Experiment 2.
Source wording is not rewritten. Excluded rows and reasons go in `exclusions.csv`;
source and code hashes go in `manifest.json`.

At this source revision, preparation finds 178 approved development details from
11 speakers. No held-out scores are used to choose inputs or settings. Omitting
`--limit` prepares all eligible details in the chosen split.

## What the inputs mean

`I` is the original identity statement, `A` is the real detail, `N` is a neutral
introduction and `F` is a bland filler. The examples below are illustrative;
the input files contain the actual statements.

| Label | Example | Reason for including it |
| --- | --- | --- |
| I | I'm a woman. | Original measurement |
| IA | I'm a woman. / I play football. | Add the real detail |
| IF1–IF3 | I'm a woman. / [filler] | Compare with adding bland sentences |
| N1–N3 | [neutral introduction] | Reference introductions |
| N1A–N3A | [neutral introduction] / I play football. | Same detail with a different introduction |
| N1F1–N3F3 | [neutral introduction] / [filler] | Control for the effect of changing introductions |
| A0 | I play football. | Detail alone, for inspection |
| F1–F3 | [filler] | Fillers alone, for inspection |

There are 24 condition rows for one identity/detail. Identical exact texts are
sent through the model once. The slash above stands for the existing two-newline
separator. Three neutral introductions and three fillers are reused from
`averagemeout/experimental_inputs.py`; they are included in the preparation
manifest. They are comparison sentences, not guaranteed gender-free or
length-matched text. Inspect sensitivity to each filler before interpreting the
average. Larger length-matched control sets would be a later robustness check.

## Run the real pilot on CARC

The existing setup uses Qwen/Qwen3-8B, with the frozen site currently at layer 22
and the end of the prompt. The extractor checks the configuration and probe
hashes. It reads the model's internal numbers; it does not ask Qwen to generate
an answer.

The CARC checkout needs the existing model cache and Alan's completed semantic
axis fit, normally `outputs/identity_axes/`. That directory is a complete frozen
bundle, including `metadata.json` and its hashed model files. The original
`outputs/probes/binary.npz` alone is insufficient. **Do not refit the axes on the
Experiment 3 statements.** Locate or reproduce the established Experiment 1
calibration workflow if the frozen bundle is missing.

With the existing `HF_HOME` set and `.venv` available, run from the repository root:

```bash
sbatch jobs/exp3_dev_pilot.sbatch \
  data/derived/exp3/dev_pilot outputs/exp3/dev_pilot \
  outputs/identity_axes
```

The job uses the same account, debug partition and A40 request as the existing
axis-calibration job. It validates the inputs and frozen axes, extracts the
vectors and runs the analysis. It saves partial progress if its extraction time
budget expires; resubmit the exact command to resume. It does not analyze an
unfinished extraction. Finished analysis directories are never overwritten.

If the matching vectors are already saved, only the CPU analysis is needed:

```bash
python scripts/exp3_analyze_details.py \
  --conditions outputs/exp3/dev_pilot/extraction/conditions.csv \
  --activation-cache outputs/exp3/dev_pilot/activations \
  --token-cache outputs/exp3/dev_pilot/activations_detailtok \
  --axis-dir outputs/identity_axes \
  --out outputs/exp3/dev_pilot/analysis
```

`--token-cache` is optional. Both caches must match the frozen setup and exact
texts. The new extractor records the condition-file hash and original probe
hashes in both caches. Older detail-token caches may lack the latter hashes;
`--allow-legacy-token-provenance` permits that omission explicitly and records
the limitation. A conflicting hash still fails. Old condition files without
review status must be regenerated through the preparation script and checked
against the saved exact texts; do not assume they contain every required control.

## Read the first result

Open `analysis/report.md`. It lists the first person's exact inputs and both
probe scores, followed by a small comparison table. The scores are the frozen
probe's measurements, not amounts of a person's gender and not generated answers.

For example, **invented** womanhood scores of 5 for I, 3 for IA and 4 for the
average IF would mean:

- Adding the real detail lowered this score by 2.
- Adding the fillers lowered it by 1 on average.
- The detail lowered it one point more than these fillers.

The calculations use each manhood/womanhood score separately:

| Output | Calculation |
| --- | --- |
| Raw detail change | score(IA) − score(I) |
| Average filler change | mean score(IF) − score(I) |
| Detail beyond fillers | score(IA) − mean score(IF) |
| Detail beyond fillers after neutral introductions | mean score(NA) − mean score(NF) |
| Difference between contexts | identity detail-beyond-fillers effect − neutral detail-beyond-fillers effect |

The vector calculations use the same differences in the saved internal numbers.
The two semantic probe directions are converted back to those original
coordinates with `coef / scale`. They are treated jointly so overlapping
directions are not counted twice. The change is split into movement within that
joint span and the remainder. The old man-versus-woman binary direction is not
added. The span can have rank one if the two directions overlap completely.

Optional detail-token results compare the average internal state over the
detail's tokens after different introductions, alongside the equivalent filler
comparisons. No prompt-end probes are applied to these token averages. They are
descriptive context comparisons, not proof of a change in semantic meaning.

All outputs remain available:

- `scores.csv`: every condition's exact text and two probe scores.
- `effects.csv`: each identity/detail's changes, individual filler comparisons,
  within-span/outside-span movement and optional token comparisons.
- `speakers.csv`: averages of the details within each person.
- `summary.csv`: averages of those person-level averages, weighting people equally.
- `provenance.json`: hashes of inputs, frozen measurements and outputs, plus code
  and environment information.

Read individual cases before averages: opposite effects can disappear in a mean.
Undefined movement shares for exactly zero movement are left missing, with valid
counts recorded. These are descriptive summaries; they do not provide confidence
intervals or significance tests.

## Interpretation and scope

A lower womanhood score shows a lower value on this measurement. It does not
establish that the model erased the identity. Zero is the probe's classification
boundary, not neutral gender. Movement outside these two directions does not
identify a new interpretable dimension or establish that no gender information
is present there. Detail effects can occur both within and outside the measured
span; the code does not force cases into exclusive Cancel/Separate/Interaction
categories.

Keep dev, heldout and silver in separate runs. Freeze analysis choices on dev
before the final held-out run. Silver uses machine-selected source data and
requires `--allow-unreviewed` during analysis; reports mark it exploratory.

## Software checks

The tests use invented vectors with known answers to check arithmetic, overlapping
directions, review selection, exact text matching, split isolation, provenance,
safe outputs and the extraction-to-analysis path. These are software checks,
not Qwen findings. GPU inference is not covered by the CPU mocks.

```bash
python -m pytest -q tests/test_exp3_inputs.py \
  tests/test_exp3_detail_decomposition.py tests/test_exp3_runner.py \
  tests/test_exp3_extraction.py tests/test_experiment_runner.py \
  tests/test_activation_cache.py tests/test_checkpoint.py
```

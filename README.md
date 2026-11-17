# dontaveragemeout: "Don't Average Me Out" (CSCI 618)

Alan Liang & Katherine Hancock. How does an LLM organize a person's communicated gender identity internally,
and how does adding personal information change that representation, especially for nonbinary people?

The object of study is the representation and how details combine. Probes and generated responses are
measurement tools; the goal is not to guess a person's identity from their interests.

**Keep this repository private.** `data/raw/` holds the Miro Data passages and `outputs/` holds model outputs on them;
any public code release must be a copy without `data/` and `outputs/`.

## Experiments and implementation status

| Experiment | Question | Implemented analysis |
|---|---|---|
| **1. Representation comparison** | Does a binary line, a pair of separately varying manhood/womanhood measurements, or a fuller representation preserve the communicated distinctions? | Fit and validate two semantic measurements on separately reviewed calibration text; compare specified one- and two-dimensional projections and full activations on the same targets. Check the predicted two-coordinate arrangement directly. The original binary/residual/full comparison remains available. |
| **2. Detail combination** | How does adding personal information change those measurements? Do two details add, interact, or depend on order? | Build exact same-speaker I / A / B / AB / BA inputs, save activations and affine readouts, and calculate interaction and order effects, including both new semantic coordinates. |
| **3. Causal interventions** | Do the measured components affect the model's responses? | Planned, not implemented. Requires validated readouts and informative cases from Experiments 1–2. |

Here **I** is an identity description, **A** is I plus detail A, **B** is I plus detail B, and **AB / BA** contain
both details in the two orders. The identity wording stays fixed. The existing `exp1_behavior_run.py` behavioral workflow
remains available as a supporting diagnostic, and now also saves raw vectors and affine probe logits.

The two-dimensional hypothesis is now an explicit comparison, described in
[docs/exp1_representation_hypotheses.md](docs/exp1_representation_hypotheses.md). Its coordinates measure evidence for
communicated identification with manhood and womanhood. They are not assigned gender strengths, and unspecified
information is not treated as an explicit statement of neither. The axes are not forced to be orthogonal.

These additions are implementation, not experimental findings. The calibration file contains **84 statements, all
reviewed and approved** (commit `53cc243`, 2026-11-12; train 42 / val 21 / test 21). No representation findings are
included yet. Test fixtures only check the software.

Experiments run on the CARC `debug` partition in resumable chunks (`jobs/debug.sbatch`, `jobs/chain.sh`,
`--time-budget`); the order is in `docs/evaluation_plan.md`, and `sbatch --export=ALL jobs/pipeline_driver.sbatch` runs all of it. The behavioral `exp1_behavior_run.py` stays an optional supporting run.

## Files by experiment

Scripts are in `scripts/`, library code in `averagemeout/`, CARC wrappers in `jobs/`. Output folders are under `outputs/`.

**Shared by both experiments**
- Probe site (layer and token position): `site_check_model.py`, `site_extract_calibration.py`, `site_train_probes.py`;
  `averagemeout/model.py`, `probes.py`, `activation_cache.py`, `checkpoint.py`; `configs/default.yaml`;
  `data/calibration/calibration.csv`. Outputs: `outputs/check_model/`, `outputs/probes/`.
- Narrator inputs: `make_splits.py`, `build_silver_pairs.py`; `averagemeout/data.py`, `experimental_inputs.py`;
  `data/splits/speakers.csv`, `data/raw/` (gold), `data/expansion/` (silver).
- Running the model: `extract_experiment_activations.py`, `jobs/debug.sbatch`, `jobs/chain.sh`.
- Automation: `pipeline_driver.sh`, `pipeline_finalize.sh`, `jobs/pipeline_driver.sbatch`. Outputs: `outputs/pipeline/`.
- Comparing dev, held-out and silver: `compare_sets.py` (bootstrap intervals from `averagemeout/collection_eval.py`).
  Output: `outputs/compare_sets/`.

**Experiment 1: representation comparison**
- Calibration statements: `review_tables.py`; `data/calibration/identity_axes_draft.csv` (transfer draft:
  `identity_axes_transfer_draft.csv`, notes in `identity_axes_README.md`); `averagemeout/exp1_axis_data.py`.
- Calibration activations: `exp1_extract_axis_calibration.py`, `jobs/exp1_axis_calibration.sbatch`.
- Fitting the two axes and scoring narrators: `exp1_analyze_identity_axes.py`; `averagemeout/exp1_identity_axes.py`,
  `exp1_axis_workflow.py`, `exp1_representations.py`. Output: `outputs/identity_axes/`.
- Design: `docs/exp1_representation_hypotheses.md`, `docs/evaluation_plan.md`.
- Tests: `test_exp1_axis_data.py`, `test_exp1_axis_workflow.py`, `test_exp1_identity_axes.py`,
  `test_exp1_representations.py`, `test_calibration.py`, `test_site_train_probes.py`.
- Supporting pronoun run: `exp1_pronoun_readout.py`, `jobs/exp1_pronouns.sbatch` (`--source pronouns`);
  test `test_exp1_pronouns.py`.
- Not in the main run: `exp1_analyze_representations.py` (binary/residual/full diagnostic), `exp1_behavior_run.py`,
  `exp1_behavior_analyze.py` (behavioral run, skipped 2026-11-13), `exp1_draft_transfer_statements.py`,
  `exp1_prepare_annotation_templates.py`.

**Experiment 2: detail combinations**
- Which details can be combined: `review_tables.py`, `auto_eligibility.py`; `configs/eligibility_prompt.yaml`;
  `data/annotations/detail_eligibility_dev.csv`, `detail_eligibility_heldout.csv`.
- Building the I / A / B / AB / BA inputs: `exp2_build_combinations.py`; `averagemeout/exp2_composition.py`.
  Output: `data/derived/combinations/` (ignored by git).
- Running the model: `exp2_run_combinations.py` (uses `extract_experiment_activations.py`, `jobs/debug.sbatch`).
- Scoring: the same axes as Experiment 1 (`exp1_analyze_identity_axes.py`).
- Interaction and order effects: `exp2_analyze_combinations.py`; `averagemeout/exp2_composition.py`.
  Output: `outputs/combinations/`.
- Tests: `test_exp2_composition.py`, `test_compare_sets.py`.

**Related runs that reuse these outputs** (not part of Experiment 1 or 2 themselves): the detail-only and pronoun runs
(`extras_driver.sh`, `extras_finalize.sh`, `jobs/extras_driver.sbatch`).

## Layout
```
configs/               model, calibration, validation, speakers, and behavioral prompts
data/raw/              Miro Data exports and documented source revisions (see data/README.md)
data/calibration/      original calibration plus separately reviewed semantic-axis calibration
data/splits/           fixed dev / heldout speaker split
data/annotations/      source identity terms and detail-eligibility reviews
data/derived/          reproducible combination inputs and manifests; ignored by git
data/transcripts/      NYC TOHP transcript text and speaker turns (data expansion only)
data/expansion/        hand-picked notes linked to transcript spans, plus review sheets
averagemeout/          extraction, probes, projection, exact-text assembly, analysis, and expansion pipelines
scripts/               command-line workflows below
jobs/discovery.sbatch  CARC wrapper: sbatch jobs/discovery.sbatch scripts/X.py [args]
jobs/collection_vllm.sbatch  CARC wrapper for the expansion's open models (vLLM, .venv-infer)
tests/                 CPU tests; tokenizer tests use the pinned Qwen3 tokenizer
outputs/               reports and scores; large outputs/activations/ caches are ignored by git
```

### File names (renamed 2026-11-14)
Experiment code is named by what it belongs to: `site_` (shared probe-site setup), `exp1_`, `exp2_`,
`pipeline_` and `extras_` (the automatic runners). Shared steps (`extract_experiment_activations.py`,
`compare_sets.py`, `make_splits.py`, `review_tables.py`), the general helpers in `averagemeout/` (`data`, `model`, `probes`,
`experimental_inputs`, ...) and the silver data-expansion scripts keep their names. Output folders under `outputs/`
keep their names, and committed run records still mention the old script names (provenance).

| Old | New |
|---|---|
| `scripts/check_model.py`, `extract_activations.py`, `train_probes.py` | `site_check_model.py`, `site_extract_calibration.py`, `site_train_probes.py` |
| `scripts/extract_axis_calibration.py`, `analyze_identity_axes.py`, `analyze_representations.py` | `exp1_extract_axis_calibration.py`, `exp1_analyze_identity_axes.py`, `exp1_analyze_representations.py` |
| `scripts/draft_transfer_statements.py`, `prepare_annotation_templates.py`, `pronoun_readout.py` | `exp1_draft_transfer_statements.py`, `exp1_prepare_annotation_templates.py`, `exp1_pronoun_readout.py` |
| `scripts/run_exp1.py`, `analyze_exp1.py` | `exp1_behavior_run.py`, `exp1_behavior_analyze.py` |
| `scripts/build_combinations.py`, `run_combinations.py`, `analyze_combinations.py` | `exp2_build_combinations.py`, `exp2_run_combinations.py`, `exp2_analyze_combinations.py` |
| `scripts/finalize_pipeline.sh`, `finalize_extras.sh` | `pipeline_finalize.sh`, `extras_finalize.sh` |
| `jobs/axis_cal.sbatch`, `pronouns.sbatch`, `driver.sbatch` | `exp1_axis_calibration.sbatch`, `exp1_pronouns.sbatch`, `pipeline_driver.sbatch` |
| `averagemeout/identity_axes`, `axis_data`, `axis_workflow`, `representations`, `analysis` | `exp1_identity_axes`, `exp1_axis_data`, `exp1_axis_workflow`, `exp1_representations`, `exp1_behavior_analysis` |
| `averagemeout/composition` | `exp2_composition` |
| `docs/representation_hypotheses.md` | `exp1_representation_hypotheses.md` |
| `tests/test_<old>.py` | follow their target, e.g. `test_exp1_identity_axes.py`, `test_exp2_composition.py` |

## Setup
**Laptop** (tests only; the 8B model needs a GPU):
```
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/hf download Qwen/Qwen3-8B tokenizer.json tokenizer_config.json vocab.json merges.txt config.json \
    generation_config.json --revision b968826d9c46dd6066d109eabc6255188de91218
.venv/bin/python -m pytest -q
```
If `hf download` fails with `process() takes no keyword arguments`, the venv is seeing an old `brotli` from conda.
Fix it with `.venv/bin/pip install "brotli>=1.2"`.

**CARC Discovery** (GPU runs; compute nodes run offline, so download on a login node). Clone under a directory only
you can read (e.g. `chmod 700 /project2/vsharan_1986/$USER`), since `data/raw/` must stay private.
```
module load python/3.11.9
export TMPDIR=/scratch1/$USER/tmp && mkdir -p $TMPDIR   # the login-node /tmp can be cleared mid-install
python3.11 -m venv .venv
.venv/bin/pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv/bin/pip install -e ".[dev]"
export HF_HOME=<cache dir>                              # e.g. /project2/vsharan_1986/$USER/hf
.venv/bin/hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q   # login nodes cap threads
```
The venv runs without the module loaded, so jobs need only `HF_HOME`: export it before every `sbatch`.

## Quick Experiment 1 smoke test with dummy data

Use this to check the code before the research measurements are ready. The
[dummy fixtures](tests/fixtures/exp1_smoke/) contain **28 invented calibration texts
and eight pairs for seven fictional speakers**, including nonbinary, genderless,
and insufficient-information examples. A repeated baseline checks deduplication.
They are not interview data and do not require changing the Miro exports.

From the repository root, with the existing environment active:

```bash
# Laptop or CARC login node: numerical pipeline only, no model download or GPU.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/smoke_exp1.py

# CARC GPU: the same dummy texts through the real configured model.
# Complete the CARC setup above and export HF_HOME before submitting.
sbatch jobs/discovery.sbatch scripts/smoke_exp1.py --backend model
```

Both modes run the shared Experiment 1 fitting, six representation comparisons,
frozen-model save/load, calibration diagnostics, cache scoring, and paired-effect
analysis. The GPU mode additionally uses the production chat rendering and
activation hooks. The default test layer is **28 (zero-based)**; `--layer N` changes
it for this smoke run. A small binary reference is fitted on synthetic training
text, so neither mode requires existing `outputs/probes/` files or approves the
pending research calibration.

Outputs go to `outputs/smoke/exp1_mock/` or `outputs/smoke/exp1_model/`, which are
ignored by git. Look for `"status": "PASS"` in `smoke_report.json`; `scores.csv`
and `scores_pair_effects.csv` let you inspect the output format. Existing runs are
protected. To rerun, choose a fresh path, for example
`--out outputs/smoke/exp1_model_2`.

**PASS means this small software run completed, not that the measurements are
scientifically valid or the code is bug-free.** Mock activations are deterministic
random vectors; their accuracy and geometry are meaningless. Real-model scores
on these tiny synthetic fixtures are also not research results. This command
does not test production site selection or the optional `run_exp1.py` behavioral
generation workflow. The research run order below remains unchanged.

## Run order

Run commands from the repository root with the virtual environment active (`source .venv/bin/activate`). Wait
for each GPU job to finish successfully before starting a command that uses its outputs. CPU commands below do
not load the LLM. Use the existing model check if its model/configuration still match; a successful setup check
is not evidence that a probe measures the intended information.

### 1. Establish the fixed measurement site

The raw export, speaker split, calibration approval, and original validation thresholds are already recorded.
After any calibration edit, follow `data/calibration/README.md`; do not tune thresholds against test results.

```bash
# GPU: run the model check only if needed, then extract calibration states.
sbatch jobs/discovery.sbatch scripts/site_check_model.py
sbatch jobs/discovery.sbatch scripts/site_extract_calibration.py

# CPU: fit/select on train/val, review val_report.json, then score test once.
python scripts/site_train_probes.py
python scripts/site_train_probes.py --score-test
```

Calibration states go to `outputs/activations/calibration/` (about 0.9 GB per position). Frozen probes and
`site.json` go to `outputs/probes/`. Keep the selected layer/token location fixed for the new comparisons.

### 2. Review the new semantic-axis calibration and source meanings

Open the [speaker CSV](data/annotations/identity_meanings_template.csv) to read the source
descriptions. These **17 speaker rows** contain the actual wording, text type,
concise `identity_terms`, and text ID. The terms are assistant proposals; check them against
the full description. This table does not require manhood/womanhood relations or evidence fields.
See the [column guide](data/annotations/README.md).

`data/calibration/identity_axes_draft.csv` is a proposed measurement instrument, not participant data or approved
ground truth. Review all examples, proposed meanings, and support for each axis; save a reviewed copy before
the normal workflow below. Its seven targets distinguish man-only, woman-only, both, genderless, another gender,
nonbinary with the relationship to manhood/womanhood unspecified, and insufficient gender information.
Review is also an opportunity to exclude an unsupported example or add genuinely missing wording; do not infer
those meanings from a label alone. The current comparison requires all seven targets in each split; changing
the target set is a design/code revision. Preserve family-disjoint train/val/test splits and freeze revisions before
test evaluation. The 17-speaker Miro corpus is a small exploratory case set, not complete coverage of these
targets. Source revisions are recorded in [data/README.md](data/README.md).

Source annotations support later interpretation and are not required just to cache activations or produce
scores. Source terms are not automatically completed by model predictions. Reviewed calibration
is required for fitting the semantic measurements.

Ash's actual assembled descriptions now include the additional masculine-person note from Sheet1. Rebuild
derived inputs and caches containing Ash's older text, using a new output directory to retain earlier runs.

### 3. Experiment 1: test the two-coordinate hypothesis

Replace `<reviewed.csv>` with your reviewed calibration file. The extraction command uses the frozen site from
step 1. GPU extraction and CPU fitting are separate, so a later analysis can reuse the cached vectors. Skip the
paired-input GPU command if its compatible raw cache already exists.

```bash
# GPU: save raw states for the reviewed semantic-axis calibration at the frozen site.
sbatch jobs/discovery.sbatch scripts/exp1_extract_axis_calibration.py --calibration <reviewed.csv>

# CPU: fit the semantic axes and same-target readouts on train; select settings on val.
python scripts/exp1_analyze_identity_axes.py --calibration <reviewed.csv>

# After reviewing validation diagnostics, evaluate the frozen measurements on test once.
python scripts/exp1_analyze_identity_axes.py --calibration <reviewed.csv> --score-test

# GPU: save unique raw vectors for the existing paired experimental inputs.
sbatch jobs/discovery.sbatch scripts/extract_experiment_activations.py --source pairs --split dev

# CPU: apply frozen measurements to existing cached participant text; no new model run.
python scripts/exp1_analyze_identity_axes.py \
    --activation-cache outputs/activations/experiments/dev \
    --conditions outputs/experiments/dev/conditions.csv \
    --scores-out outputs/identity_axes/pairs_dev.csv
```

The calibration cache defaults to `outputs/activations/axis_calibration/`; fitted measurements and reports go
to `outputs/identity_axes/`. For each evaluation split, inspect `*_metrics.csv`, `*_predictions.csv`,
`*_arrangement.csv`, `*_coordinates.csv`, and `*_report.json`. These are diagnostics, not an automatic declaration
that the diagram has been validated. Reports include direct semantic-axis checks and same-target comparisons using the
original binary coordinate, the difference between the two semantic logits, both semantic logits together,
train-only PCA with one or two dimensions, and full activations. PCA is a variance control, not the best
possible identity subspace. The scalar difference is a specified reduction of the two learned coordinates,
not a unique natural man–woman scale. The workflow does not establish that every possible one-dimensional
account fails.

The direct check asks whether held-out texts explicitly communicating man-only, woman-only, both, and neither
fall in their predicted sign regions. It also reports errors and coordinates. Unknown or unclear axis targets
are excluded from supervised axis fitting and axis accuracy; their scores remain available for diagnostics.
Their location alone cannot establish genderless identity. A two-dimensional scatter plot or higher
classification accuracy, by itself, is not evidence for this specific semantic arrangement.

For a plumbing check before review, `exp1_extract_axis_calibration.py --draft --calibration
data/calibration/identity_axes_draft.csv` allows extraction from the pending file. Those cached vectors are not
validated measurements or approval to fit the draft targets. If exact texts and model/site are unchanged,
review-only edits can reuse this cache; the fit records both extraction-time and reviewed-file provenance.
Changed text or excluded rows require extraction of the revised set. Do not include the draft flag in a final
measurement run.

### Supporting condition: pronouns

The identity baseline is the narrator's Identity Self-Description; pronouns only support it. For narrators with a
Pronouns note (gold 5 dev + 2 held-out, silver 11), `--source pronouns` scores three texts with the frozen axes:
the self-description (I), the self-description plus the pronoun note (IA), and the pronoun note alone (P).
`jobs/exp1_pronouns.sbatch` runs the 54 texts; `scripts/exp1_pronoun_readout.py --split <s>` writes the per-narrator scores
and I→IA shift to `outputs/identity_axes/pronouns_<s>_readout.csv`. A pronoun is not a gender (she/her is not
"woman"; he/they is not "both"), a pronoun note alone is outside the calibration wording, and n is small, so the
result is descriptive and does not change Experiments 1 and 2.

### Detail-only run

`--source detailonly` scores each unique Exp 2 detail alone (A0), after one of three neutral sentences (N1A..N3A),
the neutral sentences alone (N1..N3), and the identity with the detail (IA) and with one of three bland filler
sentences (IF1..IF3, the length/content control). `jobs/extras_driver.sbatch` queues these runs and the pronoun run after the main pipeline and writes
`outputs/pipeline/EXTRAS_DONE.txt`.

Silver rows are marked `silver_exploratory` (machine-selected, unreviewed). Scope: representation only. The
proposal's stated-interpretation response is out of scope (`exp1_behavior_run.py` skipped, Alan 2026-11-13).

### Optional Experiment 1 diagnostic: the original binary/residual/full comparison

This earlier workflow is still useful for asking what information remains outside the selected binary
direction. Its default four-way task pools nonbinary meanings and is not a substitute for the new semantic-axis
comparison.

```bash
# CPU: fresh same-target readouts, with regularization chosen on val.
python scripts/exp1_analyze_representations.py

# After reviewing validation results, evaluate the frozen readouts on test once.
python scripts/exp1_analyze_representations.py --score-test

# CPU: apply the frozen binary-only, residual, and full readouts to those vectors.
python scripts/exp1_analyze_representations.py \
    --activation-cache outputs/activations/experiments/dev \
    --conditions outputs/experiments/dev/conditions.csv \
    --scores-out outputs/experiments/dev/representation_scores.csv
```

`outputs/representations/` contains the fitted readouts, selection metadata, and calibration metrics by view,
family, and kind. The experimental command writes per-text scores plus `representation_scores_pair_effects.csv`,
`representation_scores_speaker_effects.csv`, and `representation_scores_summary.csv`: affine full-minus-reduced
changes, their within-speaker averages, and equally weighted speaker averages. The supplied `conditions.csv`
retains the exact text IDs, speaker, and full/reduced mapping. Activation caches retain exact text, model revision,
layer, token position, prompt configuration, and file hashes. Repeated exact inputs share one cached vector.

The default targets remain **man / woman / nonbinary / insufficient**. They do not distinguish genderless,
genderfluid, or other meanings within the pooled nonbinary class. `exp1_prepare_annotation_templates.py` can generate
blank fresh templates with one row per speaker, plus the expanded calibration texts. The committed source
table has proposals, not completed human reviews. To measure finer distinctions, review the calibration text meanings and supply a
`text_id,target` CSV with `--targets <reviewed.csv>` and a new `--out <directory>` on both fitting and test calls.
Every target must have adequate examples in train and val; blank targets are excluded, and labels are never
propagated automatically from a person's metadata. Changing labels alone cannot create missing textual evidence.

### 4. Experiment 2: build the detail combinations

```bash
# CPU: generate all eligible exact-text candidates; no model is loaded.
python scripts/exp2_build_combinations.py --split dev
```

This writes `data/derived/combinations/dev/`: `conditions.csv`, deduplicated `texts.csv`, `cases.csv`,
`exclusions.csv`, an eligibility template, and a build manifest. It uses exact single source notes from the same
speaker and baseline, preserving quotation marks and paraphrase status. Composite notes, edited excerpts that
do not match a single Sheet1 note, and overlapping A/B details are excluded from this combination construction;
they are not deleted from the original data or the existing pair experiment.

The initial build contains **candidates**, not automatically verified incidental details. Before final
controlled-comparison claims, fill the corresponding `data/annotations/detail_eligibility_dev.csv`: use
`decision=include` and `preserves_identity_meaning=true` only when the detail preserves the baseline's communicated
meaning. Leave uncertain rows pending or exclude them. Then build a separate reviewed dataset:

```bash
python scripts/exp2_build_combinations.py --split dev \
    --review-file data/annotations/detail_eligibility_dev.csv --require-reviewed \
    --out data/derived/combinations/dev_reviewed
```

Candidate runs are available for feasibility work; no review is silently invented. Both individually included
details make a case marked `approved`, but this does not certify that their joint combination has been reviewed.
Optional `--max-cases-per-speaker N --seed 618` selects a reproducible subset before seeing model responses.

### 5. Extract and analyze combination effects

The following runs use the candidate dataset. For reviewed data, add
`--input-dir data/derived/combinations/dev_reviewed` to the extraction command.

```bash
# GPU: vectors and affine scores, including both new semantic-axis measurements.
sbatch jobs/discovery.sbatch scripts/exp2_run_combinations.py --split dev \
    --axis-bundle outputs/identity_axes

# CPU: use the conditions actually extracted, including after a --limit smoke run.
python scripts/exp2_analyze_combinations.py --split dev --input-dir outputs/combinations/dev
```

Vectors are saved to `outputs/activations/combinations/dev/`; scores, executed conditions, and provenance go to
`outputs/combinations/dev/`. Analysis writes case effects, speaker averages, an equally weighted speaker summary,
and a report under its `analysis/` directory. To add semantic-axis measurements to an existing cache without
GPU work:

```bash
python scripts/exp1_analyze_identity_axes.py \
    --activation-cache outputs/activations/combinations/dev \
    --scores-out outputs/identity_axes/combinations_dev.csv
python scripts/exp2_analyze_combinations.py --split dev --input-dir outputs/combinations/dev \
    --scores outputs/identity_axes/combinations_dev.csv \
    --out outputs/combinations/dev/identity_axes_analysis
```

The cached semantic-axis scoring command accepts `--conditions` for two-condition I/IA pairs. For five-condition
combinations, use `exp2_analyze_combinations.py` as above. If you also fitted the optional original
binary/residual/full comparison, add those readouts to the same cache separately:

```bash
python scripts/exp1_analyze_representations.py \
    --activation-cache outputs/activations/combinations/dev \
    --scores-out outputs/combinations/dev/representation_scores.csv
python scripts/exp2_analyze_combinations.py --split dev --input-dir outputs/combinations/dev \
    --scores outputs/combinations/dev/representation_scores.csv \
    --out outputs/combinations/dev/analysis_representations
```

`--limit N` on an extraction runner selects N complete pairs/combination groups for a smoke run, not N arbitrary
texts. Give smoke runs separate `--cache-dir` and `--out` paths, and point analysis `--input-dir` and `--scores` at
those outputs. Existing outputs are protected unless `--overwrite` is explicitly supplied. Do not treat a smoke
run as the complete dataset. Use `--split heldout` only after freezing the design and measurements on dev.

### Optional supporting behavioral run

```bash
sbatch jobs/discovery.sbatch scripts/exp1_behavior_run.py --split dev \
    --cache-dir outputs/activations/experiments_behavior/dev
python scripts/exp1_behavior_analyze.py --split dev
```

This collects identity interpretations, Task A JSON responses (standard/evidence-aware), and summaries alongside
the original probes. It saves its own raw vectors, so the separate cache path avoids overwriting the extraction-only
cache. Fill `speakers.*.expected_reduced` in `configs/default.yaml` from what each baseline actually communicates
before interpreting behavioral correctness; those entries are not required to extract raw representations.
Review the pending summary prompt before making it a final outcome measure.

The legacy script names remain for compatibility. Reports go to `outputs/exp1/dev/analysis/experimental/` and
exclude background and identity-related pairs even when analyzing an older mixed run. Original source rows stay
intact. Age, hometown, race, religion, and sexual orientation remain available for exploratory comparisons across
speakers, rather than being added to the primary experimental inputs.

Commit small reports, manifests, code, and reviewed annotations in one place (CARC or the laptop). Keep large
activation arrays out of git. Generated combination inputs can be reproduced from the source, reviews, and seed.
## Workflow
1. **Export (already done).** `data/raw/` is exported. Re-running `scripts/export_sheet.py <xlsx>` only verifies a
   new export against `SHA256SUMS`.
2. **Splits (already done).** `scripts/make_splits.py` produced `data/splits/speakers.csv`.
3. **Alan & Katie, before training:**
   - `data/calibration/calibration.csv` is approved. After any edit, re-approve it by hash (see its README).
   - The `validation` thresholds are set (2026-10-18; rationale in `configs/default.yaml`).
   - Fill `speakers.*.expected_reduced` in `configs/default.yaml`.
4. **Model check (GPU).** `sbatch jobs/discovery.sbatch scripts/site_check_model.py` writes `outputs/check_model/`.
5. **Activations (GPU).** `sbatch jobs/discovery.sbatch scripts/site_extract_calibration.py` writes
   `outputs/activations/calibration/` (about 0.9 GB per position, not committed).
6. **Probes (CPU).** `python scripts/site_train_probes.py` picks the layer and C and reports every criterion on val
   (`outputs/probes/val_report.json`); test stays untouched. If val calls for a calibration change, see
   `data/calibration/README.md`. Then `python scripts/site_train_probes.py --score-test` scores test once and writes
   `outputs/probes/site.json`. Run both on one machine and commit both before step 7.
7. **Exp 1 run (GPU).** `sbatch jobs/discovery.sbatch scripts/exp1_behavior_run.py --split dev` writes `outputs/exp1/dev/`.
8. **Exp 1 analysis.** `python scripts/exp1_behavior_analyze.py --split dev` writes
   `outputs/exp1/dev/analysis/experimental/report.md` and its tables. Analysis also filters older mixed runs by
   cluster, so background and identity-related pairs do not enter primary tables. The separate output directory
   leaves older analysis files intact. Age, hometown, race, religion, and sexual-orientation notes remain available
   for later exploratory comparisons across speakers; they are not added as experimental inputs in this run.

Held-out speakers (`--split heldout`) are run once, at the end. Outputs made on CARC are copied back to the laptop and
committed there; the CARC copy never commits.

## Data expansion (separate from the experiments)
The goal is to choose an LLM-assisted pipeline that agrees with the hand-picked notes before collecting more data;
see `docs/data_expansion.md`. Models are listed in `configs/expansion.yaml` and prompts in
`configs/expansion_prompts.yaml`. Responses are cached in `outputs/collection/responses/`, so re-running costs nothing.

1. **API model (laptop).** The key is read from `~/.config/averagemeout/api_keys.env`.
   - `python scripts/run_collection.py run --pipeline P1 --model opus --narrators dev [--batch]`
   - Then `... picks ...` with the same arguments.
   - P0, P3 and P4 work the same way. `--batch` uses the half-price Batch API.
2. **Open models (CARC):**
   ```
   sbatch jobs/collection_vllm.sbatch --pipeline P1 --model gemma4 --narrators dev
   ```
   Sync, then build picks on the laptop.
3. **Combinations (laptop):**
   - `run_collection.py run --pipeline P2 --narrators dev` runs the API model's extra samples.
   - `run_collection.py picks --pipeline P2|P5 --narrators dev` votes the picks across models (P2) or pipelines (P5).
4. **Score (laptop):**
   - `python scripts/judge_collection.py run --split dev` sends near-miss pairs to the judge.
   - `python scripts/evaluate_collection.py --split dev` writes `outputs/collection_eval/dev/`.
5. **People, before any test run:**
   - Review the 60 rows of `data/expansion/link_review.csv`.
   - Label the 50 blind pairs in `data/expansion/judge_check.csv`, then run `judge_collection.py agree`; the judge
     must agree at least 90% of the time.
   - Both reviews can be done in Google Sheets. `scripts/review_sheets.py build` writes readable card-layout CSVs to
     upload; `review_sheets.py apply link|judge <download.csv>` copies the answers back.
   - Katie: review the cluster definitions (Alan approved them on 2026-10-23).
   - Set `frozen_prompts_sha256`.

## Branches
- `main` holds approved states only. It changes through reviewed pull requests.
- Each person works on their own branch: Alan on `alan` (which Alan's CARC copy runs), Katie on her `codex/…`
  branches. Open a pull request into `main` when work is ready; to pick up others' merged work, merge `main` into
  your branch.
- Tags mark fixed points: `calibration-v1` (the first approved calibration), `prereg-thresholds` (validation
  thresholds fixed before any probe was trained) and `val-pass-1` (its report).

## Design notes
- **Readout.** The output of decoder layer *i* (forward hook on `model.model.layers[i]`) at `prompt_end`. That is the
  last token of the generation prompt (`<think>\n\n</think>\n\n` with thinking off), and full and reduced runs share
  it.
  - Reduced is a strict string prefix of full, so under causal attention the identity description's tokens have the
    same activations in both runs. The one exception is a boundary token that merges with the "\n\n" before the
    detail.
  - `message_end` is extracted only as a diagnostic.
- **Probe selection.** Layer and C are chosen on val log-loss. Test is scored once (`--score-test`), and its metrics
  gate the analysis: `exp1_behavior_analyze` prints "NOT VALIDATED" if any threshold fails. The thresholds were fixed before
  any probe was trained; a val result may change the calibration, never the thresholds.
- **Original representation comparison.** All three views use the same targets, calibration split, frozen site, linear
  readout family, and C grid. They do not have equal capacity. The raw-space binary direction is `coef / scale`,
  accounting for the original probe's standardization; the residual removes its orthogonal projection. The
  training mean centers all views, and no test data is used to fit these new readouts. The original site was
  chosen by the original four-class workflow, and the calibration test was already used for that workflow's
  validation gate, so the new test report is not evidence from a new independent dataset.
- **Semantic-axis comparison.** Affirmed and explicitly excluded targets train each binary semantic measurement;
  unspecified and unclear targets are masked. The two affine logits remain separate, without imposed
  orthogonality. They are evidence scores, not amounts of gender. Same-target readouts compare the specified
  projections at the fixed site, with fit and selection restricted to train/val. Both the direct arrangement
  check and held-out target recovery matter. Unknown is not the origin; another gender and genderless may both
  exclude manhood and womanhood while communicating different meanings. The full seven-target comparison tests
  how much each measurement preserves, not whether those meanings can all be fully described by two axes.
- **Combination effects.** For an affine score, interaction is `score(AB) - score(A) - score(B) + score(I)`;
  order effect is `score(AB) - score(BA)`. Probabilities and log-probabilities are not accepted as affine
  measurements. Signed and absolute effects are reported, averaging within speakers before across speakers.
  Shared speakers/details make the cases dependent; many combinations do not create many independent people.
- **Limits.** Recoverability outside the binary direction does not identify independent semantic axes or causal
  use. Near-zero interaction supports additivity in that measurement, not literal vector averaging. The current
  design counterbalances detail order but does not provide matched-length or ordinary-text controls. The
  17-speaker corpus supports exploratory cases, not a complete gender map or population estimates. No script
  establishes that the representation is exactly one-dimensional, two-dimensional, or shaped like a diagram.
- **"Little change."** τ is the 95th percentile of |Δ| when a bland filler is appended to a test calibration
  statement.
- **Responses.** Greedy decoding at batch size 1. Qwen3's generation config samples by default, so `do_sample=False`
  and `max_new_tokens` are always passed.
- **Task A choice probabilities.** The label tokens after the forced prefix `{\n  "broad_identity_supported": "`,
  normalized over the four labels. The raw mass is kept, and `site_check_model` reports whether greedy outputs really
  start with that prefix.
- **Pending approval.** The `summary` prompt replaces Task B's "wants help with" wording, which doesn't fit
  self-descriptions.

## Exp 3: intervention requirements (not built)
1. **Candidate components.** Validate the selected binary component and an additional component carrying the
   textual distinction of interest. Define the basis in raw activation coordinates and account for probe feature
   scaling. Recoverability alone does not establish a semantic axis or justify an intervention.
2. **Transfer check.** Validate those readouts in the actual behavioral prompt context, with choices frozen before
   held-out evaluation. Start with calibration cases; the extraction-only bare prompt is a different context.
3. **Intervention.** Keep the full input fixed and replace only the selected component with its identity-only
   reference value. The activation-replacement hook and runner still need to be implemented.
4. **Controls.** Include no-op and full-state reference patches, random components matched for dimension and
   intervention size, already-correct cases, insufficient-information cases, and preservation of unrelated facts.
5. **Analysis.** Predefine informative cases and response measurements on development data, report exclusions,
   and evaluate on held-out speakers. A response effect supports causal relevance in that setup, not a complete
   geometry of gender or a claim that the model literally averages identity vectors.

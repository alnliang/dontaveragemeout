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
| **1. Representation comparison** | What textual distinctions does the selected binary man–woman direction capture, and what remains recoverable outside it? | Save raw activations; train fresh linear readouts on the same targets using the binary coordinate, its orthogonal residual, and the full activation. Score the existing identity-only / identity-plus-detail pairs. |
| **2. Detail combination** | Do the effects of two personal details add, interact, or depend on order? | Build exact same-speaker I / A / B / AB / BA inputs, save activations and affine readouts, and calculate interaction and order effects. |
| **3. Causal interventions** | Do the measured components affect the model's responses? | Planned, not implemented. Requires validated readouts and informative cases from Experiments 1–2. |

Here **I** is an identity description, **A** is I plus detail A, **B** is I plus detail B, and **AB / BA** contain
both details in the two orders. The identity wording stays fixed. The existing `run_exp1.py` behavioral workflow
remains available as a supporting diagnostic, and now also saves raw vectors and affine probe logits.

These additions are implementation, not experimental findings. No new model runs or representation results are
included. The learned two-dimensional comparison discussed as a possible extension is **not implemented**.

## Layout
```
configs/               model, calibration, validation, speakers, and behavioral prompts
data/raw/              frozen exports of the four Miro Data tabs (see data/README.md)
data/calibration/      separate probe calibration sentences, approved by sha256
data/splits/           fixed dev / heldout speaker split
data/annotations/      review templates; meanings and detail eligibility are not filled automatically
data/derived/          reproducible combination inputs and manifests; ignored by git
averagemeout/          extraction, probes, projection, exact-text assembly, and analysis helpers
scripts/               command-line workflows below
jobs/discovery.sbatch  CARC wrapper: sbatch jobs/discovery.sbatch scripts/X.py [args]
tests/                 CPU tests; tokenizer tests use the pinned Qwen3 tokenizer
outputs/               reports and scores; large outputs/activations/ caches are ignored by git
```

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
sbatch jobs/discovery.sbatch scripts/check_model.py
sbatch jobs/discovery.sbatch scripts/extract_activations.py

# CPU: fit/select on train/val, review val_report.json, then score test once.
python scripts/train_probes.py
python scripts/train_probes.py --score-test
```

Calibration states go to `outputs/activations/calibration/` (about 0.9 GB per position). Frozen probes and
`site.json` go to `outputs/probes/`. Keep the selected layer/token location fixed for the new comparisons.

### 2. Experiment 1: compare measurements on the same task

```bash
# CPU: fresh same-target readouts, with regularization chosen on val.
python scripts/analyze_representations.py

# After reviewing validation results, evaluate the frozen readouts on test once.
python scripts/analyze_representations.py --score-test

# GPU: save unique raw vectors for the existing paired experimental inputs.
sbatch jobs/discovery.sbatch scripts/extract_experiment_activations.py --source pairs --split dev

# CPU: apply the frozen binary-only, residual, and full readouts to those vectors.
python scripts/analyze_representations.py \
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
genderfluid, or other meanings within the pooled nonbinary class. `prepare_annotation_templates.py` can generate
blank templates for the 13 exact baseline texts and the expanded calibration texts. The committed templates are
not completed labels. To measure finer distinctions, review the calibration text meanings and supply a
`text_id,target` CSV with `--targets <reviewed.csv>` and a new `--out <directory>` on both fitting and test calls.
Every target must have adequate examples in train and val; blank targets are excluded, and labels are never
propagated automatically from a person's metadata. Changing labels alone cannot create missing textual evidence.

### 3. Experiment 2: build the detail combinations

```bash
# CPU: generate all eligible exact-text candidates; no model is loaded.
python scripts/build_combinations.py --split dev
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
python scripts/build_combinations.py --split dev \
    --review-file data/annotations/detail_eligibility_dev.csv --require-reviewed \
    --out data/derived/combinations/dev_reviewed
```

Candidate runs are available for feasibility work; no review is silently invented. Both individually included
details make a case marked `approved`, but this does not certify that their joint combination has been reviewed.
Optional `--max-cases-per-speaker N --seed 618` selects a reproducible subset before seeing model responses.

### 4. Extract and analyze combination effects

The following runs use the candidate dataset. For reviewed data, add
`--input-dir data/derived/combinations/dev_reviewed` to the extraction command.

```bash
# GPU: vectors and affine scores, including the new same-target readouts.
sbatch jobs/discovery.sbatch scripts/run_combinations.py --split dev \
    --representation-bundle outputs/representations

# CPU: use the conditions actually extracted, including after a --limit smoke run.
python scripts/analyze_combinations.py --split dev --input-dir outputs/combinations/dev
```

Vectors are saved to `outputs/activations/combinations/dev/`; scores, executed conditions, and provenance go to
`outputs/combinations/dev/`. Analysis writes case effects, speaker averages, an equally weighted speaker summary,
and a report under its `analysis/` directory. To add the new readouts to an existing cache without GPU work:

```bash
python scripts/analyze_representations.py \
    --activation-cache outputs/activations/combinations/dev \
    --scores-out outputs/combinations/dev/representation_scores.csv
python scripts/analyze_combinations.py --split dev --input-dir outputs/combinations/dev \
    --scores outputs/combinations/dev/representation_scores.csv \
    --out outputs/combinations/dev/analysis_representations
```

`--limit N` on an extraction runner selects N complete pairs/combination groups for a smoke run, not N arbitrary
texts. Give smoke runs separate `--cache-dir` and `--out` paths, and point analysis `--input-dir` and `--scores` at
those outputs. Existing outputs are protected unless `--overwrite` is explicitly supplied. Do not treat a smoke
run as the complete dataset. Use `--split heldout` only after freezing the design and measurements on dev.

### Optional supporting behavioral run

```bash
sbatch jobs/discovery.sbatch scripts/run_exp1.py --split dev \
    --cache-dir outputs/activations/experiments_behavior/dev
python scripts/analyze_exp1.py --split dev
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

## Design notes
- **Readout.** The output of decoder layer *i* (forward hook on `model.model.layers[i]`) at `prompt_end`. That is the
  last token of the generation prompt (`<think>\n\n</think>\n\n` with thinking off), and full and reduced runs share
  it.
  - Reduced is a strict string prefix of full, so under causal attention the identity description's tokens have the
    same activations in both runs. The one exception is a boundary token that merges with the "\n\n" before the
    detail.
  - `message_end` is extracted only as a diagnostic.
- **Probe selection.** Layer and C are chosen on val log-loss. Test is scored once (`--score-test`), and its metrics
  gate the analysis: `analyze_exp1` prints "NOT VALIDATED" if any threshold fails. The thresholds were fixed before
  any probe was trained; a val result may change the calibration, never the thresholds.
- **Representation comparison.** All three views use the same targets, calibration split, frozen site, linear
  readout family, and C grid. They do not have equal capacity. The raw-space binary direction is `coef / scale`,
  accounting for the original probe's standardization; the residual removes its orthogonal projection. The
  training mean centers all views, and no test data is used to fit these new readouts. The original site was
  chosen by the original four-class workflow, and the calibration test was already used for that workflow's
  validation gate, so the new test report is not evidence from a new independent dataset.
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
  normalized over the four labels. The raw mass is kept, and `check_model` reports whether greedy outputs really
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

# dontaveragemeout: "Don't Average Me Out" (CSCI 618)

Alan Liang & Katherine Hancock. How does an LLM combine a person's communicated gender identity with other
personal details, especially for nonbinary people?

**Keep this repository private.** `data/raw/` holds the Miro Data passages and `outputs/` holds model outputs on them;
any public code release must be a copy without `data/` and `outputs/`.

## Experiments
- **Exp 1 (built).** Full vs. reduced passages, i.e. the same identity description with or without one personal
  detail from the **Experimental details** clusters. Background-comparison and identity-related details are
  excluded before applying `--limit`; all original data stays in `data/raw/`. They are compared on:
  - a binary man–woman probe score `s`;
  - a 4-class identity-information probe (man / woman / nonbinary / insufficient);
  - model responses: the doc's identity-interpretation question, Task A JSON (standard and evidence-aware arms),
    and a short summary.
- **Exp 2 (deferred).** Activation patching starts only after the probes pass validation; see the requirements below.

## Layout
```
configs/default.yaml   model, generation, calibration approval, validation thresholds, speakers table
configs/prompts.yaml   doc prompts (Markdown escapes removed) + Task A choice prefix + summary (pending approval)
data/raw/              the four Miro Data tabs, exact, final (see data/README.md)
data/calibration/      probe calibration sentences, approved by sha256 (see its README)
data/splits/           speakers.csv: dev / heldout speakers
averagemeout/          data.py, model.py, probes.py, behavior.py, analysis.py
scripts/               export_sheet, make_splits, check_model, extract_activations, train_probes, run_exp1, analyze_exp1
jobs/discovery.sbatch  CARC wrapper: sbatch jobs/discovery.sbatch scripts/X.py [args]
tests/                 pytest; runs on a laptop (real Qwen3 tokenizer + a tiny random model, no weights)
outputs/               run outputs, tracked in git except outputs/activations/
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

## Workflow
1. **Export (already done).** `data/raw/` is exported. Re-running `scripts/export_sheet.py <xlsx>` only verifies a
   new export against `SHA256SUMS`.
2. **Splits (already done).** `scripts/make_splits.py` produced `data/splits/speakers.csv`.
3. **Alan & Katie, before training:**
   - `data/calibration/calibration.csv` is approved. After any edit, re-approve it by hash (see its README).
   - The `validation` thresholds are set (2026-10-18; rationale in `configs/default.yaml`).
   - Fill `speakers.*.expected_reduced` in `configs/default.yaml`.
4. **Model check (GPU).** `sbatch jobs/discovery.sbatch scripts/check_model.py` writes `outputs/check_model/`.
5. **Activations (GPU).** `sbatch jobs/discovery.sbatch scripts/extract_activations.py` writes
   `outputs/activations/calibration/` (about 0.9 GB per position, not committed).
6. **Probes (CPU).** `python scripts/train_probes.py` picks the layer and C and reports every criterion on val
   (`outputs/probes/val_report.json`); test stays untouched. If val calls for a calibration change, see
   `data/calibration/README.md`. Then `python scripts/train_probes.py --score-test` scores test once and writes
   `outputs/probes/site.json`. Run both on one machine and commit both before step 7.
7. **Exp 1 run (GPU).** `sbatch jobs/discovery.sbatch scripts/run_exp1.py --split dev` writes `outputs/exp1/dev/`.
8. **Exp 1 analysis.** `python scripts/analyze_exp1.py --split dev` writes
   `outputs/exp1/dev/analysis/experimental/report.md` and its tables. Analysis also filters older mixed runs by
   cluster, so background and identity-related pairs do not enter primary tables. The separate output directory
   leaves older analysis files intact. Age, hometown, race, religion, and sexual-orientation notes remain available
   for later exploratory comparisons across speakers; they are not added as experimental inputs in this run.

Held-out speakers (`--split heldout`) are run once, at the end. Outputs made on CARC are copied back to the laptop and
committed there; the CARC copy never commits.

## Branches
- `main` holds approved states only, and it is the only code the CARC copy runs. It changes through reviewed pull
  requests; after one is merged, run `git pull` (fast-forward only) on the laptop, then sync to CARC.
- Work that awaits review lives on a topic branch, e.g. `calibration-v2` (a calibration revision awaiting approval
  by hash). Delete the branch once its pull request is merged.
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
  gate the analysis: `analyze_exp1` prints "NOT VALIDATED" if any threshold fails. The thresholds were fixed before
  any probe was trained; a val result may change the calibration, never the thresholds.
- **"Little change."** τ is the 95th percentile of |Δ| when a bland filler is appended to a test calibration
  statement.
- **Responses.** Greedy decoding at batch size 1. Qwen3's generation config samples by default, so `do_sample=False`
  and `max_new_tokens` are always passed.
- **Task A choice probabilities.** The label tokens after the forced prefix `{\n  "broad_identity_supported": "`,
  normalized over the four labels. The raw mass is kept, and `check_model` reports whether greedy outputs really
  start with that prefix.
- **Pending approval.** The `summary` prompt replaces Task B's "wants help with" wording, which doesn't fit
  self-descriptions.

## Exp 2 requirements (not built)
1. **Identity basis.** Take the SVD of the σ-scaled 4-class directions after projecting out the binary direction and
   the probe's man − woman contrast. Keep singular values ≥ 1e-3·max and record k. Random controls use the same k,
   plus k = 1 against the binary direction.
2. **Transfer check.** Check that the frozen probes still read out in the Task A context (refit at the same site if
   not), and run a causal check on calibration texts first.
3. **Controls.** A full-state ceiling (Q = I) and random subspaces drawn from the activation covariance (≥ 20 seeds).
   Log the patched fraction of ‖src − h‖².
4. **Restoration.** Measure it in centered log-prob space, only for pairs whose full-vs-reduced distance exceeds a
   threshold fixed in advance. Report eligible and excluded counts.
5. **Scope.** Controlled pairs, the standard arm, batch size 1. The patch hook sits beside the readout hook in
   `model.py`.

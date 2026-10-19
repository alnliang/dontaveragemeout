# Text-meaning and detail-eligibility annotations

These tables are separate from the unchanged Miro exports. They are preparation
artifacts, not new ground truth about a person's gender. All decisions start as
`pending`; nobody's identity or intended meaning has been inferred from hobbies.

## Review the proposed entries

The committed `identity_meanings_template.csv` now contains **assistant proposals**
for the 13 descriptions, so there is concrete wording and coding to review.
`annotation_source=assistant_proposal` records their origin; every `review_status`
remains `pending` and every human `reviewer` remains blank. These are hypotheses
about what each text communicates, not approved labels or predictions from the
experimental model.

Read the source `text`, compare the two proposed relations and their literal
evidence, and check the additional meaning and `annotation_notes`. Correct any
entry you disagree with. Only after reviewing a row should you add your name to
`reviewer` and change its status to `approved`; leave unresolved cases pending.
`unclear` is a valid proposed interpretation, not a request to force a yes/no answer.

Ash's exact additional Sheet1 note appears in `proposed_additional_text`. That
column flags a proposed input revision. It is **not** appended to the current
experimental input, used as axis evidence, or silently given the existing text ID.
Incorporating it into the experiment will require updating the matched baseline
and its dependent inputs together. The current text remains byte-for-byte intact.

The template-generation script continues to produce blank fresh templates. It
does not recreate or automatically approve these proposed annotations.

- `identity_meanings_template.csv`: the 13 distinct exact reduced descriptions,
  with their speaker and quotation/paraphrase metadata. Use `communicated_meaning`
  to record what the wording supports, including distinctions that a broad
  nonbinary label would pool. A blank description of a feature means unknown, not
  absence. Multiple people with identical text share this text-level row.
  The new `manhood_relation` and `womanhood_relation` fields separately record
  `affirmed`, `excluded`, `unspecified`, or `unclear`. Review the proposed values.
  Use `manhood_evidence` and `womanhood_evidence` for literal supporting
  wording and `other_communicated_meaning` for distinctions such as genderless,
  fluid, or aporagender that those two relations do not exhaust. Record a reviewer
  and set `review_status=approved` only after checking the text. A description
  affirming womanhood without discussing manhood leaves the latter unspecified;
  generic nonbinary wording does not establish both or neither.
- `detail_eligibility_dev.csv` and `detail_eligibility_heldout.csv`: exact single-note
  candidates for Experiment 2, including the identity baseline and source rows.
  Review a detail once instead of reviewing every generated combination.

For each detail, set `decision` to `include`, `exclude`, or `pending`. An `include`
also needs `preserves_identity_meaning=true`. Read the actual baseline and detail:
a note in a hobby/work category can still communicate additional identity
information. Keep such cases pending or exclude them from the controlled subset.
The original text is never edited by these decisions. Both details passing review
does not guarantee that every assembled A+B pair is coherent; inspect `cases.csv`
for incompatible contexts or time periods before a final analysis.

Build the reviewed development set with:

```bash
python scripts/build_combinations.py --split dev \
  --review-file data/annotations/detail_eligibility_dev.csv --require-reviewed --overwrite
```

Until rows are approved this deliberately yields no reviewed groups. The default
builder (without `--require-reviewed`) produces marked candidate inputs for
inspection and technical smoke runs. Held-out eligibility may be annotated before
evaluation, but selection must not be changed after seeing held-out model effects.

## Semantic-axis calibration

The primary two-coordinate experiment uses the separate pending draft
[`../calibration/identity_axes_draft.csv`](../calibration/identity_axes_draft.csv).
Read its [review instructions](../calibration/identity_axes_README.md) and the
[hypothesis design](../../docs/representation_hypotheses.md). These instrument
examples are assistant-drafted, not participant text. The source annotations
above remain a separate record: no model prediction fills or approves them.

## Optional finer targets for the original binary/residual diagnostic

The existing four-class measurements still pool genderless/agender and other
nonbinary descriptions. This change does not invent finer calibration labels.
To prepare exact-text annotation tables without replacing existing reviews:

```bash
python scripts/prepare_annotation_templates.py --out data/derived/annotation_templates
```

Copy `calibration_targets_template.csv` to a separately named reviewed file. Its
`target` cells are initially blank. Fill only meanings supported by the exact
calibration text, using a documented target definition consistently across splits.
There must be examples of each measured target in train and validation; one
speaker or one wording cannot establish a general identity geometry. Do not reuse
held-out performance to invent or revise target definitions.

Pass the completed file to a **new** measurement run directory:

```bash
python scripts/analyze_representations.py --targets data/annotations/calibration_targets.csv \
  --out outputs/representations_finer
```

The optional target CSV is joined by exact `text_id`; missing or blank targets
remain unannotated. No labels are automatically propagated, and neither this
table nor the personal annotations are added to the LLM's input. If the existing
calibration corpus does not contain enough wording for a distinction, additional
separately reviewed calibration examples and fresh extraction are needed. Do not
claim that the current pooled probe already measures that distinction.

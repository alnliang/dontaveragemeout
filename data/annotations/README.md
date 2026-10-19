# Text-meaning and detail-eligibility annotations

These tables record what the collected wording communicates and which personal
details are suitable for controlled comparisons. They are preparation artifacts,
not new ground truth about a person's gender.

## Review the proposed entries

`identity_meanings_template.csv` has **17 rows, one per speaker**, even when people
share identical prepared wording. Its annotations are **assistant proposals**:
all reviews are pending. Open the [readable review](identity_meanings_review.md)
for wrapping text and one section per person. The axis coding is expandable so
it does not dominate the original description. CSV files cannot store wrapping
or column widths; this reading view provides formatting without changing the data.

After editing the CSV, refresh the view with `python scripts/render_identity_review.py`.

| Column | Purpose |
|---|---|
| `speaker_name` | The person whose prepared description is being reviewed. |
| `text` | The actual identity-description input, retaining quotation marks. |
| `text_type` | Whether that wording is quoted, paraphrased, or mixed. |
| `identity_terms` | Concise supported terms, such as genderless, fluid, or aporagender, including meanings the two axes miss. This is not a second paraphrase of the text. |
| `manhood_relation`, `womanhood_relation` | The proposed categorical reading: `affirmed`, `excluded`, `unspecified`, or `unclear`. |
| `manhood_evidence`, `womanhood_evidence` | Exact supporting words from `text`; leave blank when a relation is unspecified. |
| `review_status` | Whether the entry is pending, approved, or excluded. No reviewer-name field is required. |
| `text_id` | A computed exact-text identifier used by the code; do not edit it manually. |

For example, `I am a trans woman` supports `womanhood_relation=affirmed` with
`womanhood_evidence=trans woman`. Its manhood relation is `unspecified`, with no
evidence: the sentence does not explicitly discuss it. Masculine presentation
does not itself establish manhood, and generic nonbinary wording does not
establish both or neither.

Check the text, terms, relations, and evidence together. Correct any proposal you
disagree with, then mark the row `approved`; leave unresolved
cases pending. `unclear` is a valid interpretation, not a request to force a binary
label. No long meaning summary or explanation column is required.

### What the axis fields can and cannot tell us

The manhood/womanhood relations are annotations for one candidate hypothesis.
They ask whether the wording affirms or excludes each relationship. They do not
measure strength of identification, masculinity/femininity, or a person's place
on a spectrum. The evidence fields make these limited coding decisions checkable.

Two descriptions can receive the same axis labels while communicating different
identities: having no gender differs from having a gender outside man and woman.
The full text remains primary, and `identity_terms` keeps useful distinctions
visible without claiming to exhaust the description. Testing whether a model
preserves these distinctions beyond the two-axis measurements is part of the
project. Do not pool people solely because their axis labels match.

Amaree's assembled data has two identity strings differing only in whitespace.
The review row uses the first exact version; the code checks that the other variant
differs only in whitespace. Raw wording stays intact. Identical text across people
may share a cached activation, but speaker rows and experimental results stay separate.

The template-generation script creates blank fresh tables without overwriting
these proposals or recording human approval.

Ash's description now includes the existing Sheet1 note `I "mostly identif[y] as a masculine person"`.
It is part of the actual reduced and full inputs in the 29 assembled rows for Ash,
with mixed quotation/paraphrase metadata. It remains a description of masculinity,
not an automatic affirmation of manhood. Rebuild derived inputs and caches that
contain the earlier Ash text; do not reuse its old text ID. The source revision is
recorded in [../README.md](../README.md).

## Review detail eligibility

`detail_eligibility_dev.csv` and `detail_eligibility_heldout.csv` contain exact
single-note candidates for Experiment 2, including the identity baseline and source
rows. Review a detail once instead of reviewing every generated combination.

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

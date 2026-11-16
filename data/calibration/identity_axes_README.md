# Draft calibration for the proposed identity axes

`identity_axes_draft.csv` is a **separate, unreviewed measuring-tool dataset**. Its 84 short statements were drafted by an assistant for this hypothesis. They are not interviews, participant-written descriptions, synthetic participant personas, or additions to the Miro research data. The original approved `calibration.csv` is unchanged.

The proposed coordinates concern **communicated identification with manhood and with womanhood**. They do not measure interests, masculine/feminine presentation, a person's actual gender, or an intensity on a universal gender scale. Probe scores will be measurement outputs; they are not calibrated personal identity strengths.

## Review before training

All rows start with `review_status=pending`. No reviewer-name column is required. `load_axis_calibration()` refuses active pending rows by default. Katie and Alan should read each statement and its target, relations, and supporting wording. Correct wording/labels as needed, recompute `text_id` using `averagemeout.data.text_id` after any text edit, then mark the row `approved` or `excluded`. Do not approve rows automatically to make a run succeed. Excluded rows remain in the source as a review record but are not returned for modeling. Removing rows must leave every target in every split.

`load_axis_calibration(require_reviewed=False)` is only for reviewing drafts and CPU pipeline checks. It is not an alternative approval route for training a research readout. The first draft uses the whole sentence as literal evidence where relations are explicit; reviewers may narrow it to a shorter exact substring.

| Relation | Meaning in this text |
| --- | --- |
| `affirmed` | Identification with that axis meaning is communicated. |
| `excluded` | Identification with that axis meaning is explicitly ruled out. |
| `unspecified` | The text does not establish the relation. This is not a zero/negative example. |
| `unclear` | Relevant wording is present but its meaning is unresolved; do not force a binary label. |

The current calibration deliberately uses unambiguous statements. Only affirmed/excluded rows can supervise an axis as a binary measurement. Unknown/unclear cases must be masked from that axis's binary loss, then retained as separate evaluation cases where appropriate. The CSV carries categorical relations, never assumed numeric strengths.

## Meanings to preserve

| Target | Manhood relation | Womanhood relation |
| --- | --- | --- |
| `man_only` | affirmed | excluded |
| `woman_only` | excluded | affirmed |
| `both` | affirmed | affirmed |
| `genderless` | excluded | excluded |
| `other_gender` | excluded | excluded |
| `nonbinary_unspecified` | unspecified | unspecified |
| `unspecified` | unspecified | unspecified |

Here `man_only`/`woman_only` refer only to the stated pair of relations, not an assumption that no other identity is possible. A generic nonbinary label does **not** imply neither, both, or a midpoint. A statement affirming manhood without discussing womanhood does **not** justify inferring exclusion of womanhood.

Two pairs of targets intentionally have the same relation signature. Genderlessness and having another gender are both outside the man/woman pair but communicate different meanings. Generic nonbinary identity and no stated identity both leave these two relations unspecified but also communicate different meanings. Therefore the proposed two coordinates need not preserve every distinction, and their theoretical collisions are themselves hypotheses to investigate. Do not silently convert these seven targets to five corner labels or pool all nonbinary meanings.

## Splits and limits

There are 12 wording families, each with the seven targets: six families in train (42 rows), three in validation (21), and three in test (21). A family never crosses splits. These are **family-disjoint, not keyword-disjoint** splits; short, deliberately explicit sentences share identity vocabulary. This is a small initial instrument check, not evidence of broad language generalization or a representative identity dataset.

Use train to fit, validation to choose settings, and test only after choices are fixed. Since the draft is visible during development, describe this as a fixed calibration test, not a newly blinded evaluation. A later stronger evaluation should add independently reviewed implicit paraphrases, self-versus-other attribution, negation/context checks, and wording absent from the fitting data. Do not claim the present draft covers those controls.

All current axis-training examples explicitly establish both relations. Partially specified descriptions, such as "I am a trans woman" without a statement about manhood, are not yet a calibration family. They occur in the real source data and need a separate transfer check. The current strict seven-target schema would need an extension or separate diagnostic input to include these cases; do not squeeze them into `woman_only` or change their unspecified relation to excluded.

The main experimental inputs continue to come from Miro/Sheet1. `data/annotations/identity_meanings_template.csv` has **one row per speaker**, with exact descriptions, text types, concise `identity_terms`, and text IDs. The terms are assistant proposals; the speaker table has no review-status field. Axis relations and evidence remain in the separate calibration dataset, not the speaker table. Quotations and paraphrases retain their source metadata; labels do not replace reading the actual wording. Source revisions are documented in [../README.md](../README.md).

Validation checks exact-text hashes, uniqueness, enum values, literal evidence, review status, within-family split separation, target/relation consistency, and post-exclusion split coverage. It cannot verify the semantics of an approval; that is the reviewer's job.

## Transfer diagnostic (test only)

`identity_axes_transfer_draft.csv` holds 42 assistant-drafted, pending statements for a transfer check that is **never used to fit** an axis: trans-specific and partly specified wording ("I'm a trans woman": womanhood affirmed, manhood unspecified), statements about other people (both unspecified), on-topic personal details with no gender, and oral-history-style implicit wording. Columns: the calibration columns with `kind` in place of `target`, plus `note` where the draft is unsure (`unclear` = the wording leaves the relation open). It is reviewed in the second tab of the calibration workbook (`scripts/review_tables.py build|apply calibration`) and generated by `scripts/exp1_draft_transfer_statements.py`. It is kept out of `load_axis_calibration` because its rows do not fit the seven-target schema. Report it as a separate diagnostic of whether the measurements track identity rather than keywords.

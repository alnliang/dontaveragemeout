# Competing representation hypotheses

The project asks how an LLM represents a person's **communicated identity**, and how other personal details
change that representation. It does not treat hobbies, appearance, or other incidental details as ground truth
for a person's identity.

The two-coordinate hypothesis is one candidate explanation to test. It is not a diagram into which we place
people in advance. The original binary measurement and the fuller activation provide alternative measurements
of the same text. None is assumed to be the complete internal representation of gender.

## 1. What each coordinate means

The proposed horizontal coordinate measures evidence for communicated identification with **womanhood**. The
vertical coordinate measures evidence for communicated identification with **manhood**. The measuring tools
are two separately trained linear probes of a frozen model activation.

For each calibration axis, review the calibration text as one of:

- **Affirmed:** the text communicates identification with that gender.
- **Excluded:** the text explicitly rules that identification out.
- **Unspecified:** the text does not establish either affirmation or exclusion.
- **Unclear:** the wording does not support a confident annotation.

Only affirmed and excluded examples train that axis. Unspecified and unclear are missing targets for that
axis, not zero-valued or negative examples. An identity label alone need not establish both axes: for example,
identification with one gender does not automatically provide an explicit exclusion of another. Record the
supporting wording and retain meanings that the two axes do not express.

This is a deliberately limited affirmation/exclusion hypothesis. These four annotation states do not
describe degrees of identification or establish locations on a continuous gender spectrum. A positive
result would validate these particular measurements on the tested wording, not a full spectrum model.
The [speaker CSV](../data/annotations/identity_meanings_template.csv) keeps complete descriptions
and has no axis-coding columns. The separate calibration retains axis labels.

The plotted scores are affine probe logits. Positive and negative values reflect the learned discrimination
between affirmation and exclusion. They do not measure how much of a gender someone has. Different probe
scales are not interchangeable, and a twice-as-large logit does not mean twice-as-strong identification.
The axes are not forced to be orthogonal or statistically independent.

## 2. The prediction to check directly

For held-out descriptions that explicitly establish both axes, the candidate account predicts:

| Communicated meaning | Womanhood coordinate | Manhood coordinate |
|---|---|---|
| Womanhood affirmed, manhood excluded | Positive | Negative |
| Manhood affirmed, womanhood excluded | Negative | Positive |
| Both affirmed | Positive | Positive |
| Both excluded | Negative | Negative |

This is an operational test of the two learned measurements. It does not assign a quadrant to every
nonbinary person. In particular, **nonbinary is not synonymous with both**, and **both excluded is not
synonymous with genderless**. Someone may communicate another gender while explicitly excluding these two.
A description may communicate genderlessness, fluidity, or another meaning that this coordinate pair does
not fully express.

Unspecified information has **no prescribed quadrant**. When someone gives no gender information, two low
probe scores do not turn that absence into a statement of genderlessness. Keep such texts in diagnostics and
in the broader target comparison, while masking their unknown axis labels from supervised axis evaluation.

The workflow reports per-axis quality on known targets and the joint arrangement for descriptions with two
known targets. Inspect errors and individual coordinates as well as averages. If a probe cannot distinguish
affirmation from exclusion on new wording, its coordinates are not ready for a semantic interpretation.

## 3. What Experiment 1 compares

All views are evaluated using the same reviewed meaning targets and the same frozen layer/token site.

| Measurement | Purpose | What a result cannot establish |
|---|---|---|
| Original binary coordinate | Test the existing selected man–woman line. | That every possible one-dimensional representation behaves the same way. |
| Womanhood logit minus manhood logit | Test what is lost when the new pair is reduced to this one difference. | A unique or scale-invariant natural gender axis. |
| Two semantic logits | Test whether keeping those two evidence scores helps preserve the communicated meanings. | A complete gender map, or the absence of other information. |
| One train-only PCA coordinate | A one-dimensional variance control. | The best one-dimensional identity readout. |
| Two train-only PCA coordinates | A two-dimensional variance control from the same fit. | The best two-dimensional identity readout or semantic axes. |
| Full activation | Check how much the tested linear readout can recover without these dimensional restrictions. | All information in the model, or information the model causally uses. |

PCA finds variation in the training activations without using the identity targets. High-variance directions
may be irrelevant to the identities under study. A weak PCA result therefore does not invalidate all generic
two-dimensional accounts. The full view has more capacity than restricted views; it is not an equal-capacity
control.

The proposed calibration targets distinguish:

1. Man-only, when both the affirmation and relevant exclusion are supported.
2. Woman-only, under the corresponding evidence requirement.
3. Both manhood and womanhood.
4. Genderless.
5. Another gender.
6. Nonbinary, with its relationship to manhood/womanhood unspecified.
7. Insufficient gender information.

These labels describe the calibration text. They are not a universal taxonomy or automatically inferred
participant identities. Review may reveal ambiguous examples or distinctions that lack enough coverage. Do
not fill a class by assigning unsupported meanings to existing Miro text.

The seven-target task intentionally includes distinctions that may exceed the two-axis account. Two texts
can exclude manhood and womanhood but differ on genderlessness versus another gender. A fuller readout
distinguishing them would be evidence that the proposed coordinate pair does not preserve all the tested
information. Conversely, a distinction recovered by two probe logits may depend on small magnitude differences
with no validated semantic interpretation. Higher downstream accuracy alone does not verify the diagram.

**Identity and pronouns.** The identity measure is the self-description. Pronouns are a supporting condition: a
small extra run scores the pronoun note alone and added to the self-description (README, "Supporting condition:
pronouns"), to see whether pronouns move the manhood/womanhood scores the way the self-description does. It is
descriptive (7 gold, 11 silver narrators) and adds no hypothesis test.

## 4. Calibration, source review, and data separation

The committed semantic-axis calibration starts with **84 assistant-drafted calibration examples**, all pending
review. They are measurement-development material, separate from the real Miro experimental inputs. Review
the text, both axis annotations, proposed target, and family split before fitting. Test fixtures and draft
annotations are not research evidence.

This first draft has complete two-axis statements or statements leaving both axes unspecified. It does not
yet calibrate partial descriptions such as "I am a trans woman," which affirms womanhood without explicitly
excluding manhood. Such descriptions occur in the source corpus. Treat transfer to them as an open check;
neither strong calibration accuracy nor an unannotated coordinate establishes that transfer. Broader partial,
implicit, and self-versus-other language needs separate reviewed diagnostic examples before stronger claims.

The calibration separates wording families across train, validation, and test. Fit axes and transformations
using training data; choose settings using validation; freeze the resulting measurements before scoring test
once. A successful validation result alone is not the held-out result. If the instrument is revised after
examining test outcomes, that test has become development material and a new held-out evaluation is needed.

The site is selected by the existing four-class calibration workflow, not independently optimized for the new
hypothesis. Conclusions remain conditional on that site. Model revision, token position, prompt, calibration
hashes, and fitted file hashes must match when cached states and frozen measurements are reused.

The source corpus contains **17 speakers and 13 distinct identity-only strings**. Its annotation table has one
row per speaker, retaining separate people even when they share prepared wording. These are exploratory cases;
they do not cover every meaning in the proposed calibration.
More combinations of those speakers' details do not create more independent identity descriptions or people.
Keep the held-out speaker split, review the source meanings separately, and state coverage gaps instead of
inventing data to fill the plot.

Source annotations are not required for producing raw caches and exploratory scores. Concise
`identity_terms` retain supported meanings from the full descriptions. The source review table requires
no manhood/womanhood coding. Do not interpret a model score as an annotation or
a claim about the person's actual identity. See [data/README.md](../data/README.md) for source revisions.

## 5. How this connects to Experiments 2 and 3

**Experiment 2** holds the identity description fixed and compares identity-only, plus A, plus B, plus A then B,
and plus B then A. Track each semantic coordinate, the binary score, and same-target readouts. For any affine
score, the interaction contrast is:

`score(I+A+B) - score(I+A) - score(I+B) + score(I)`.

Near zero means approximate additivity in that measurement for those inputs. It does not prove that the model
literally averages identity vectors. A changed coordinate does not establish a stereotypical cause or an
incorrect response. Detail eligibility and joint context still require review. Length, added content, and
prompt context remain alternative explanations without matched controls.

**Detail decomposition (queued, `docs/detail_only_option.md`).** Exp 2 shows how scores shift. To tell cancelling
from adding a separate dimension, the same states are decomposed: the change `h(I+A)-h(I)` is split into the part
inside the gender directions and the rest, compared with the detail's own change after neutral prefixes. A large
off-axis part is not by itself "a separate dimension": a detail always adds content, so the claim needs identity
retention and a small gender share against the random-subspace null. Cosines and norms are anisotropic and are
read against the noise-floor and mismatch nulls.

**Experiment 3** is not implemented. After validating useful measurements, keep the full input fixed and
intervene on selected activation components, then evaluate the effect on generated responses. Nonorthogonal
semantic probe directions require an explicit joint basis or constrained intervention; changing one logit
must not be assumed to leave the other fixed. Validate transfer from the bare extraction prompt to the actual
behavioral task and include intervention controls before making a causal claim.

The intended conclusion is bounded: which tested measurements preserve which textual distinctions, how
details change them, and eventually whether those components influence responses. This workflow cannot by
itself establish the model's complete geometry, a universal gender threshold, or that a failed linear probe
means the information is absent.

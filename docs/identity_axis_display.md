# A genderless reference at the origin

The optional display puts **womanhood on x** and **manhood on y**, with the mean
of the **training genderless calibration statements at (0, 0)**. These are the
communicated identity meanings measured by the existing probes. Masculinity and
femininity would require different calibration and should not replace these axis
labels.

The conceptual distinction is:

| What the statement explicitly communicates | Womanhood | Manhood |
| --- | --- | --- |
| Woman only | Affirmed | Excluded |
| Man only | Excluded | Affirmed |
| Both man and woman | Affirmed | Affirmed |
| No gender, neither man nor woman | Excluded | Excluded |
| Another gender, neither man nor woman | Excluded | Excluded |
| Nonbinary without specifying either relation | Unspecified | Unspecified |
| No gender information | Unspecified | Unspecified |

An upper-right label of **both** is more specific than **nonbinary**. The latter
does not determine a location on these two measurements. Explicitly neither is
also not unique to agender/genderless descriptions: another gender can exclude
both while communicating something different. Keep all seven targets distinct.

## How the numerical display works

The original values are affine classifier scores (logits). Zero in an original
score is its classification boundary, not an absence of gender. For display only:

```text
x = womanhood logit - mean womanhood logit of TRAIN genderless examples
y = manhood logit - mean manhood logit of TRAIN genderless examples
```

The exact origin label is **training genderless mean (reference)**. In the current
calibration, six training statements explicitly communicate having no gender and
excluding both manhood and womanhood. Only these statements define the origin.
Other-gender, unspecified, validation, test, and narrator examples do not set it.

This translation does not rescale, clip, or classify points. Values may be
negative. A point's position relative to this reference is not by itself an
affirmation/exclusion decision; the original decision boundaries are drawn as
separate dashed lines. Raw logits are retained alongside display coordinates.

Centering the training mean is a plotting convention, not evidence that the model
has an intrinsic agender origin. Individual training and held-out genderless
examples may fall elsewhere. All other examples retain their measured locations;
unknown examples are never placed at the origin just because information is
missing. The existing raw-score arrangement diagnostics are still the relevant
test of the proposed affirmed/excluded relations.

## Run after the calibration extraction and axis fit finish

The display uses saved calibration vectors and the frozen axis bundle. It needs
no new Qwen inference and does not change the extraction, fitted probes, original
thresholds, Experiment 3 score differences, or vector decomposition. A constant
translation cancels from all score differences.

Install the optional plotting dependency in the project's environment if needed:

```bash
python -m pip install matplotlib==3.10.8
```

After `scripts/exp1_analyze_identity_axes.py` has produced `outputs/identity_axes/`:

```bash
python scripts/exp1_plot_identity_axes.py --split val \
  --out outputs/identity_axis_display/val
```

Read `axes.png` or `axes.svg`. `coordinates.csv` contains exact texts, labels,
original logits, and translated coordinates. `reference.json` records the
training reference IDs, raw means, shifted decision boundaries, and source hashes.
Existing output directories are refused.

`--split train` is a descriptive fitting check. `--split test` requires the
existing frozen test evaluation (`--score-test`) to have been completed first;
it reuses the same training reference and does not choose a new origin.

This view displays calibration statements. Real narrator/detail results remain
in their existing Experiment 3 reports and retain their original raw scores.

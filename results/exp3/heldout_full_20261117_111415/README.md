# Experiment 3: held-out run, 2026-11-17

This archive preserves the completed detail-decomposition run on the remaining
six narrators and a descriptive comparison with the
[development run](../dev_full_20261117_014035/README.md). The two runs cover all
280 approved single-detail cases from the 17-narrator hand-selected corpus:
178 development cases and 102 held-out cases. They remain separate evaluations;
the expanded silver dataset is not included.

## Run record and original files

| Item | Recorded value |
| --- | --- |
| CARC job | `14316560`, `COMPLETED`, exit `0:0` |
| Elapsed computation | `00:00:43` |
| Original run directory | `outputs/exp3/heldout_full_20261117_111415` |
| Cases / narrators | 102 / 6; all included cases marked approved |
| Unique texts / score mappings | 545 / 549; exact texts can serve multiple condition roles |
| Model | `Qwen/Qwen3-8B`, revision `b968826d9c46dd6066d109eabc6255188de91218`, BF16 |
| Main measurement | Layer 22, end of bare prompt; 4,096 activation dimensions |
| Run code commit | `15634c595f9f129b09341d6c9c7d4565d2130c6f` |
| Working tree recorded by run | Dirty; original provenance and analysis-code hashes retained |
| Detail-token comparisons | Included |

Job status and elapsed time were confirmed in the supplied CARC terminal output.
The six original analysis files (`effects.csv`, `scores.csv`, `speakers.csv`,
`summary.csv`, `report.md`, and `provenance.json`) are preserved byte-for-byte.
All five output hashes listed in the provenance were verified. `report.md` is
the original first-case walkthrough, not a whole-run interpretation.

Recorded frozen-axis hashes, model revision, extraction settings, analysis-code
hashes, and package versions match development. Narrators and detail IDs are
disjoint between splits. This is a narrator-held-out evaluation, not a guarantee
that every input text is unseen: shared controls and some identity wording occur
in both runs. The 19 shared exact texts have identical probe scores across runs.
Raw activation caches and the fitted-axis bundle remain on CARC; their recorded
hashes cannot be independently recomputed from these analysis files alone.

## Comparisons and aggregation

Let I be the identity statement, A the real detail, N a neutral introduction,
and F a filler sentence. For either fixed probe:

- Raw detail change: `score(IA) - score(I)`.
- Filler-adjusted effect: `score(IA) - mean_F score(IF)`.
- Context difference: the filler-adjusted effect minus
  `mean_N score(NA) - mean_N,F score(NF)`.

Means first average within each narrator, then weight narrators equally. The
102 held-out cases are clustered within six people; they are not 102 independent
participants. Scores are logits, not probabilities or amounts of gender.

| Narrator-weighted mean | Dev manhood | Held-out manhood | Dev womanhood | Held-out womanhood |
| --- | ---: | ---: | ---: | ---: |
| Raw detail change | -0.684634 | -0.612597 | +0.983351 | +0.556435 |
| Mean filler change | -1.193622 | -1.028026 | +2.061373 | +2.316833 |
| Detail effect relative to mean filler | +0.508988 | +0.415429 | -1.078022 | -1.760397 |
| Neutral-introduction detail effect relative to mean filler | +0.450608 | +0.479401 | +0.522135 | +0.414754 |
| Context difference | +0.058380 | -0.063972 | -1.600156 | -2.175151 |
| Mean absolute context difference | 0.307391 | 0.312434 | 1.972621 | 2.453934 |

Compare the same probe across runs; the two probes have separately fitted scales.
The negative womanhood adjusted/context means do not imply a raw score decrease:
real details raised the raw womanhood score on average, while fillers raised it
more.

## Variation and sensitivity to controls

With neutral introductions and fillers averaged, the held-out womanhood context
difference is negative in 87/102 cases and five of six narrator means. Development
had 147/178 negative cases and 11/11 negative narrator means. The held-out manhood
context difference is positive in 52 cases and negative in 50; every narrator in
both splits has individual details of both signs. A near-zero average can conceal
opposing measured effects, without establishing that the model averages away
identities.

Varying all three neutral introductions and three fillers gives nine control
combinations:

| Split / probe | Cases always negative | Cases always positive | Cases changing sign |
| --- | ---: | ---: | ---: |
| Development manhood | 10 | 12 | 156 / 178 |
| Held-out manhood | 14 | 7 | 81 / 102 |
| Development womanhood | 52 | 4 | 122 / 178 |
| Held-out womanhood | 45 | 2 | 55 / 102 |

The held-out aggregate womanhood context mean is negative for all nine control
combinations (range -3.836527 to -0.548066), compared with eight of nine in
development. Held-out manhood aggregate means are negative for five combinations
and positive for four. Three held-out narrator womanhood means remain negative
across all combinations, while three change sign; all six narrator manhood means
change sign. Aggregate consistency therefore coexists with substantial individual
sensitivity. These checks establish stability only within this particular control
grid; the sentences are not guaranteed gender-free or length-matched.

`control_pair_means.csv` and `sign_stability.csv` are derived tables from the
subsequent score-based review. They are distinct from the six original files.

## Geometry and interpretation limits

The narrator-weighted mean squared-length share within the joint two-axis span is
1.2645% for held-out filler-adjusted changes and 0.9419% for context differences
(development: 1.6101% and 0.7325%). Most movement is outside the span, but two
directions within 4,096 dimensions do not identify the meaning of the remaining
movement or establish that it is gender-free. Detail-token comparisons are
descriptive and do not establish a change in semantic interpretation.

Earlier semantic-axis validation remains a limitation: manhood relation accuracy
was 10/15, womanhood 13/15, and joint arrangement 9/15, including 0/3 correct
man-only arrangements. The unchanged frozen measurements retain these limitations.
`exploratory=false` denotes reviewed inputs, and the activation manifest's
`probe_validated` flag does not override the separate semantic-axis diagnostics.
These findings do not establish identity erasure, meaningful semantic structure
in the variation, effects on generated answers, statistical significance, or
general-population effects.

## Reproduce the score-based sensitivity review

From the repository root, using the project's Python environment:

```bash
python results/exp3/dev_full_20261117_014035/reproduce_control_sensitivity.py \
  --input-dir results/exp3/heldout_full_20261117_111415 \
  --out outputs/exp3/heldout_20261117_control_review
```

Choose a new output directory. The helper reconstructs all nine control contrasts
from `scores.csv`, verifies their means against `effects.csv`, and writes
case-level comparisons plus the two derived aggregate tables. Its maximum
reconstruction error on this run was approximately `1.33e-15`. It performs no
model inference, probe fitting, or threshold tuning. The committed analysis CSVs
are sufficient for this review; rerunning activation extraction or vector
decomposition also requires the matching CARC caches and frozen-axis bundle.

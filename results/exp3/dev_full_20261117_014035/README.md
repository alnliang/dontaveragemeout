# Experiment 3: development run, 2026-11-17

This archive preserves the completed detail-decomposition run and the subsequent
descriptive review of its saved scores. It covers the entire reviewed development
split, not the six held-out narrators or the expanded silver dataset.

## Run record

| Item | Recorded value |
| --- | --- |
| CARC job | `14312943`, `COMPLETED`, exit `0:0` |
| Elapsed computation | `00:01:26` |
| Original run directory | `outputs/exp3/dev_full_20261117_014035` |
| Cases / narrators | 178 / 11; all included cases marked approved |
| Unique texts / score mappings | 937 / 949; some exact texts serve multiple condition roles |
| Model | `Qwen/Qwen3-8B`, revision `b968826d9c46dd6066d109eabc6255188de91218`, BF16 |
| Main measurement | Layer 22, end of bare prompt; 4,096 activation dimensions |
| Run code commit | `15634c595f9f129b09341d6c9c7d4565d2130c6f` |
| Working tree recorded by run | Dirty; the provenance file retains code hashes and this flag |
| Detail-token comparisons | Included |

The six original files (`effects.csv`, `scores.csv`, `speakers.csv`, `summary.csv`,
`report.md`, and `provenance.json`) are copied byte-for-byte from the downloaded
CARC analysis directory. All five output hashes recorded in `provenance.json`
were verified before committing. The run predates the branch's later optional
axis-display change; its provenance has not been rewritten to the archive commit.

`report.md` walks through the first case. It is not the whole-run interpretation.
The PNG and control-sensitivity script below were produced during the subsequent
review. Figure IDs P1–P11 follow the alphabetical order of the development
`speaker_name` values; they are display labels, not anonymization of the CSVs.

## Comparisons and aggregation

For a fixed probe score, let I be the identity description, A the real detail,
N a neutral introduction, and F a filler sentence. The filler-adjusted detail
effect is `score(IA) - mean_F score(IF)`. The context difference subtracts
`mean_N score(NA) - mean_N,F score(NF)` from that effect.

Overall means average within each narrator first and then weight narrators
equally. Counts below count cases directly; 178 related cases from 11 narrators
are not 178 independent participants. Scores are logits, not probabilities or
amounts of gender.

| Narrator-weighted mean | Manhood probe | Womanhood probe |
| --- | ---: | ---: |
| Raw detail change from identity alone | -0.684634 | +0.983351 |
| Mean filler change from identity alone | -1.193622 | +2.061373 |
| Detail effect relative to mean filler | +0.508988 | -1.078022 |
| Context difference | +0.058380 | -1.600156 |
| Mean absolute context difference | 0.307391 | 1.972621 |

The negative filler-adjusted womanhood mean does not mean the raw score declined:
the raw score rose on average, while fillers raised it more.

## Individual variation and control sensitivity

- The averaged-control womanhood context difference is negative in 147/178 cases
  and all 11 narrator means. Nine narrators nevertheless have details of both signs.
- The manhood context difference is positive in 102 cases and negative in 76;
  every narrator has details of both signs. Averaging measured effects can conceal
  opposing changes; this is not evidence that the model averages identities away.
- When both neutral introduction and filler vary over all nine combinations,
  womanhood context differences stay negative in 52 cases, stay positive in four,
  and change sign in 122. Manhood counts are 10, 12, and 156 respectively.

The following womanhood context means weight narrators equally:

| Neutral introduction | Juggling filler | Popcorn filler | Tidy-desk filler |
| --- | ---: | ---: | ---: |
| Farmers market | -1.906989 | -0.133459 | -3.653455 |
| Shared streaming account | -0.005236 | -0.752804 | -3.464718 |
| Remembering birthdays | +0.421418 | -1.547830 | -3.358331 |

Each filler gives a negative overall context mean when neutral introductions are
averaged. One of the nine separate control pairs gives a positive mean. Both facts
must be retained when describing robustness.

![Individual effects and control sensitivity](experiment3_development_results.png)

## Geometry and interpretation limits

The narrator-weighted mean squared-length share within the joint two-axis span is
1.6101% for filler-adjusted changes and 0.7325% for context differences. Outside-span
movement dominates every case. A two-dimensional span within 4,096 dimensions
does not identify the meaning of the remaining movement or show it is gender-free.

Earlier semantic-axis validation was limited: manhood relation accuracy was 10/15,
womanhood 13/15, and joint arrangement 9/15 on eligible validation statements.
These development results retain those measurement limitations. The provenance
flag `exploratory=false` indicates reviewed inputs; it is not a scientific validation
pass. The activation manifest's existing `probe_validated` flag likewise does not
override the separate semantic-axis diagnostics.

The findings describe fixed probe scores, activation geometry, and sensitivity to
these particular controls. They do not establish identity erasure, a new semantic
dimension, a change in a detail's interpreted meaning, or effects on generated
answers. No significance tests or confidence intervals are claimed.

## Reproduce the score-based sensitivity review

From the repository root, using the project's Python environment:

```bash
python results/exp3/dev_full_20261117_014035/reproduce_control_sensitivity.py \
  --out outputs/exp3/dev_20261117_control_review
```

Use a new output directory. The helper reconstructs all control-pair context
differences from `scores.csv`, checks the averaged values against `effects.csv`,
and writes case comparisons, narrator-weighted control means, and sign-stability
counts. It does not run Qwen or refit any probes.

Raw activation caches and fitted-axis bundle files were not included in the
downloaded analysis archive. They remain on CARC at the paths recorded in the
original provenance. Re-running the activation analysis therefore requires those
matching files; the committed CSVs suffice for the score-based review above.

## Held-out run completed

The remaining six narrators supply 102 eligible cases and 545 unique texts.
Job `14316560` **completed with exit `0:0` in 43 seconds** on 2026-11-17, with
results saved to `outputs/exp3/heldout_full_20261117_111415`.
The [separate held-out archive](../heldout_full_20261117_111415/README.md) contains
the original outputs, control-sensitivity summaries, and a comparison with this
development run. This directory's original six development files are unchanged;
held-out results are not pooled into them.

[`jobs/exp3_heldout_full.sbatch`](../../../jobs/exp3_heldout_full.sbatch) preserves
the submitted wrapper's operational settings and commands; only its usage/path
comments have been renamed for the versioned location. It was reconstructed from
the recorded preparation command, not downloaded from the scheduler. It requests
one A40/A100/L40S GPU, eight CPUs, 48 GB RAM, 30 minutes, and a 1,200-second internal
extraction budget, using the existing frozen axes. It performs no fitting.

# Section 6 on the test scores (no person labels)

Recorded in docs/data_expansion.md, section 8, "After test scoring (2026-11-12)". Every score is judge-only (an upper bound). No pipeline is selected under section 6: rule 6.1 fails as scored for every run, each having identity picks outside the narrator's own turns (all file Emmy Pritykin's "They, them." as Alexandra Burrus's pronouns), and the blind check of rule 6.2 was not run.

- Top run: **P5**. Tie set by rule 6.3's text (under 5 points, or overlapping intervals), among runs with kappa >= 0.6: P0_opus, P1_opus, P2, P5. By the 5-point gap alone: P5.
- Chosen by deviation: **P0_opus**, the cheapest run of the tie set by the rule's text (stability unmeasured for single-sample runs, so cost alone decides; a reading made after seeing the scores).
- P1_opus with one sample would cost $0.35 per narrator.

## Runs

|                  |   scored_picks |   off_narrator |   identity_picks |   identity_off_narrator | semantic_recall      |   strict_recall |   kappa |   kappa_strict_only |   kappa_resamples_under_0_6 |   stability |   gated_semantic_lower_bound |   gated_strict | needs_carc         |   opus_usd_per_narrator |
|:-----------------|---------------:|---------------:|-----------------:|------------------------:|:---------------------|----------------:|--------:|--------------------:|----------------------------:|------------:|-----------------------------:|---------------:|:-------------------|------------------------:|
| P0_opus          |            793 |             13 |               58 |                       3 | 0.759 [0.668, 0.840] |           0.498 |   0.726 |               0.758 |                       0     |             |                        0.771 |          0.51  |                    |                   0.208 |
| P1_gemma4        |            538 |             12 |               48 |                       2 | 0.597 [0.480, 0.686] |           0.395 |   0.627 |               0.705 |                       0.172 |       0.629 |                        0.609 |          0.407 | Gemma              |                   0     |
| P1_opus          |           1072 |              6 |               68 |                       2 | 0.763 [0.695, 0.825] |           0.525 |   0.697 |               0.713 |                       0     |       0.795 |                        0.775 |          0.537 |                    |                   0.85  |
| P2               |            615 |              8 |               43 |                       2 | 0.692 [0.592, 0.772] |           0.461 |   0.707 |               0.747 |                       0     |             |                        0.692 |          0.461 | Gemma              |                   0.85  |
| P3_opus          |            493 |             12 |               43 |                       1 | 0.524 [0.437, 0.610] |           0.307 |   0.709 |               0.741 |                       0     |             |                        0.536 |          0.319 |                    |                   0.168 |
| P4-selector_opus |           1106 |             24 |               90 |                       5 | 0.746 [0.689, 0.796] |           0.593 |   0.454 |               0.446 |                       1     |             |                        0.752 |          0.599 | selector           |                   0.35  |
| P5               |           1118 |             13 |               84 |                       2 | 0.820 [0.768, 0.870] |           0.621 |   0.608 |               0.59  |                       0.381 |             |                        0.82  |          0.621 | Gemma and selector |                   1.017 |

## Judge errors: P5's lead if only a share p of judge-only matches is real (same p for every run)

| run              |   p=1 |   p=0.8 |   p=0.64 |   p=0.45 |   p=0.3 |   p=0 |
|:-----------------|------:|--------:|---------:|---------:|--------:|------:|
| P0_opus          | 0.061 |   0.073 |    0.083 |    0.095 |   0.104 | 0.123 |
| P1_gemma4        | 0.222 |   0.223 |    0.223 |    0.224 |   0.224 | 0.225 |
| P1_opus          | 0.057 |   0.065 |    0.071 |    0.079 |   0.084 | 0.096 |
| P2               | 0.128 |   0.135 |    0.14  |    0.146 |   0.15  | 0.16  |
| P3_opus          | 0.295 |   0.299 |    0.302 |    0.305 |   0.308 | 0.313 |
| P4-selector_opus | 0.074 |   0.065 |    0.057 |    0.048 |   0.041 | 0.027 |

Worst case with unequal errors (P5 keeps only the accepted pairs the other run also has): P0_opus -0.030, P1_opus -0.009, P2 +0.085.

## Semantic recall by identity group (first sample, 3x cap)

| group           |   P0_opus |   P1_gemma4 |   P1_opus |    P2 |   P3_opus |   P4-selector_opus |    P5 |
|:----------------|----------:|------------:|----------:|------:|----------:|-------------------:|------:|
| nonbinary_other |     0.785 |       0.628 |     0.798 | 0.684 |     0.42  |              0.737 | 0.807 |
| trans_masc      |     0.843 |       0.53  |     0.851 | 0.608 |     0.674 |              0.815 | 0.884 |
| trans_woman     |     0.637 |       0.619 |     0.622 | 0.786 |     0.531 |              0.689 | 0.775 |

## Post hoc: P6, P0_opus and P5 merged (the final expansion set)

Designed after test scoring, so these figures are optimistic: three span and cluster choices were compared on these narrators before settling on P5's spans with P0's clusters. Semantic recall reuses the judge's answers on P0's and P5's own candidate pairs; P6's own candidates were not judged.

| semantic_recall | strict_recall | kappa | trans_woman_recall | picks | found_by_both |
|---|---|---|---|---|---|
| 0.851 | 0.658 | 0.642 | 0.789 | 1992 | 779 |

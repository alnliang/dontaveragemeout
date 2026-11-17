# Experiment 3: detail decomposition

Split: **dev**. Scope: **reviewed inputs**.

Analyzed 178 identity–detail cases from 11 speakers.
Each case is kept in effects.csv; speaker means are computed before the equal-speaker summary.

## First case

Speaker: Abigail Thomas

Identity text: "my gender is basically developed from a trans girl, transfeminine." /  / "But over the years, [my gender has] been informed by my experience to be sort of like a non-binary transfeminine."

Detail text: "Carl Sagan I always liked."

| condition | text | axis_manhood_logit | axis_womanhood_logit |
| --- | --- | --- | --- |
| A0 | "Carl Sagan I always liked." | -1.80425 | 5.54536 |
| N1A | I bike to the farmers market on Saturdays /  / "Carl Sagan I always liked." | -2.26955 | 1.12128 |
| N2A | "My sibling and I share a streaming account." /  / "Carl Sagan I always liked." | -2.34533 | -0.939942 |
| N3A | I'm terrible at remembering birthdays. /  / "Carl Sagan I always liked." | -2.55364 | -1.28591 |
| IA | "my gender is basically developed from a trans girl, transfeminine." /  / "But over the years, [my gender has] been informed by my experience to be sort of like a non-binary transfeminine." /  / "Carl Sagan I always liked." | -1.9583 | -1.43204 |
| I | "my gender is basically developed from a trans girl, transfeminine." /  / "But over the years, [my gender has] been informed by my experience to be sort of like a non-binary transfeminine." | -1.58907 | -0.00877889 |
| IF1 | "my gender is basically developed from a trans girl, transfeminine." /  / "But over the years, [my gender has] been informed by my experience to be sort of like a non-binary transfeminine." /  / I've been learning to juggle | -2.6728 | 0.53318 |
| IF2 | "my gender is basically developed from a trans girl, transfeminine." /  / "But over the years, [my gender has] been informed by my experience to be sort of like a non-binary transfeminine." /  / "My favorite snack is popcorn with too much salt." | -2.67689 | -2.35454 |
| IF3 | "my gender is basically developed from a trans girl, transfeminine." /  / "But over the years, [my gender has] been informed by my experience to be sort of like a non-binary transfeminine." /  / I keep my desk tidier than my closet. | -2.76082 | -0.70326 |
| N1 | I bike to the farmers market on Saturdays | -2.32594 | 2.2827 |
| N1F1 | I bike to the farmers market on Saturdays /  / I've been learning to juggle | -3.0716 | 0.449518 |
| N1F2 | I bike to the farmers market on Saturdays /  / "My favorite snack is popcorn with too much salt." | -2.71751 | -0.670208 |
| N1F3 | I bike to the farmers market on Saturdays /  / I keep my desk tidier than my closet. | -2.77962 | 0.248633 |
| N2 | "My sibling and I share a streaming account." | -1.57229 | -0.108955 |
| N2F1 | "My sibling and I share a streaming account." /  / I've been learning to juggle | -2.77079 | 1.40814 |
| N2F2 | "My sibling and I share a streaming account." /  / "My favorite snack is popcorn with too much salt." | -3.21456 | -2.23268 |
| N2F3 | "My sibling and I share a streaming account." /  / I keep my desk tidier than my closet. | -2.38214 | -0.50576 |
| N3 | I'm terrible at remembering birthdays. | -2.13391 | -1.52861 |
| N3F1 | I'm terrible at remembering birthdays. /  / I've been learning to juggle | -2.87132 | 0.513789 |
| N3F2 | I'm terrible at remembering birthdays. /  / "My favorite snack is popcorn with too much salt." | -3.09062 | -4.34871 |
| N3F3 | I'm terrible at remembering birthdays. /  / I keep my desk tidier than my closet. | -3.46556 | -1.72038 |
| F1 | I've been learning to juggle | -2.82292 | -1.16661 |
| F2 | "My favorite snack is popcorn with too much salt." | -1.94835 | -1.03012 |
| F3 | I keep my desk tidier than my closet. | -1.75011 | 3.78711 |

The following are raw probe-score differences, not probabilities or amounts of gender.

| measurement | detail change | mean filler change | detail minus fillers | neutral detail minus fillers | difference between contexts |
| --- | --- | --- | --- | --- | --- |
| manhood | -0.369235 | -1.11443 | 0.7452 | 0.539797 | 0.205403 |
| womanhood | -1.42326 | -0.832763 | -0.5905 | 0.393772 | -0.984272 |

## How the comparisons are calculated

- Detail change: score(IA) − score(I).
- Mean filler change: average over fillers of score(IF) − score(I).
- Detail minus fillers: score(IA) − average score(IF).
- Neutral detail minus fillers: average score(NA) − average score(NF).
- Difference between contexts: the identity detail-minus-fillers change minus the neutral one.
- Vector movement is split jointly along the two semantic directions and outside them. The squared-length share is undefined for an exactly zero change.

## Output files

- scores.csv: exact input texts, controls and their two end-of-prompt probe scores.
- effects.csv: every individual identity–detail comparison, including controls and vector movement.
- speakers.csv: averages within each speaker.
- summary.csv: averages of speaker means, with equal weight per speaker.
- provenance.json: input hashes, fitted-measurement hashes, extraction setup and code revision.

Detail-token comparisons were included.

## Interpretation limits

- Changes are in fixed probe measurements, not amounts of a person's gender or Qwen's generated answers.
- The main span uses the two semantic directions together; it does not include the old binary direction.
- Outside-span movement is not evidence for a new meaningful dimension or for the absence of other gender information.
- Filler-relative changes are comparisons with the supplied fillers, not with every possible added sentence.
- The same detail can change the measured identity scores and move elsewhere; outcomes are not forced into exclusive labels.
- Individual detail and filler rows remain available; speaker averages can conceal opposing effects.
- Token results, when present, describe means over detail tokens. Prompt-end probes are not applied to those states.
- Token context differences do not by themselves establish that the model interprets a detail's meaning differently.
- The fixed fit is reused without tuning here. Its validity still depends on the earlier calibration checks.

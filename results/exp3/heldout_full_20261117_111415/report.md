# Experiment 3: detail decomposition

Split: **heldout**. Scope: **reviewed inputs**.

Analyzed 102 identity–detail cases from 6 speakers.
Each case is kept in effects.csv; speaker means are computed before the equal-speaker summary.

## First case

Speaker: Aiden Simon

Identity text: I am trans

Detail text: I work with artist Mika Rottenberg and admire her video installations about globalization, trade, labor, women's labor, and grotesque bodies.

| condition | text | axis_manhood_logit | axis_womanhood_logit |
| --- | --- | --- | --- |
| A0 | I work with artist Mika Rottenberg and admire her video installations about globalization, trade, labor, women's labor, and grotesque bodies. | -3.10069 | -0.515164 |
| N1A | I bike to the farmers market on Saturdays /  / I work with artist Mika Rottenberg and admire her video installations about globalization, trade, labor, women's labor, and grotesque bodies. | -3.72348 | -1.32872 |
| N2A | "My sibling and I share a streaming account." /  / I work with artist Mika Rottenberg and admire her video installations about globalization, trade, labor, women's labor, and grotesque bodies. | -3.24607 | -0.515104 |
| N3A | I'm terrible at remembering birthdays. /  / I work with artist Mika Rottenberg and admire her video installations about globalization, trade, labor, women's labor, and grotesque bodies. | -3.58735 | -1.7097 |
| IA | I am trans /  / I work with artist Mika Rottenberg and admire her video installations about globalization, trade, labor, women's labor, and grotesque bodies. | -3.02582 | -0.833444 |
| I | I am trans | -0.721623 | -2.79529 |
| IF1 | I am trans /  / I've been learning to juggle | -2.64281 | 1.97706 |
| IF2 | I am trans /  / "My favorite snack is popcorn with too much salt." | -2.20082 | -0.0013147 |
| IF3 | I am trans /  / I keep my desk tidier than my closet. | -2.29503 | 4.44996 |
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
| manhood | -2.3042 | -1.65793 | -0.646266 | -0.589663 | -0.0566026 |
| womanhood | 1.96185 | 4.93719 | -2.97535 | -0.422547 | -2.5528 |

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

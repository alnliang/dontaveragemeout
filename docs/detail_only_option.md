# Detail-only / decomposition run (queued, 2026-11-14)

Status: queued for dev, held-out and silver (Alan: "Same as before"), after the main pipeline.

## Question
When a detail is added to a self-stated identity ("I'm a woman. I play football."), does it cancel or shift the
gender representation along the manhood/womanhood axes, add a change in other directions while the identity
stays, or get represented differently because the identity is present? Focus: how specific details change the
representation along the gender axes and beyond, not stereotypes.

## Inputs (`--source detailonly`, `detail_only_conditions`)
Per unique Exp 2 detail A: `A0` (A alone), `N1A..N3A` (neutral sentence k, blank line, A) and, once per split,
`N1..N3` (the neutral sentence alone). The neutral sentences are the first three test-split fillers of
`data/calibration/calibration.csv` (`NEUTRAL_PREFIXES`). Existing: I and I+A from Exp 2. Sizes: dev 715 texts
(178 details), held-out 411 (102), silver 6,531 (1,632).

## Measures (`averagemeout/decomposition.py`, all with frozen gold-only axes, per case, averaged per speaker first)
- `kappa`, `perp_ratio`: along the (manhood, womanhood) logits, the share of the identity's displacement from the
  neutral mean that the detail removes (1 cancels, 0 leaves it, <0 strengthens), and movement perpendicular to it.
- `share_gender`: share of `h(I+A)-h(I)` inside the span of the manhood, womanhood and binary-probe directions;
  null `null_share_random` (random subspace of the same size).
- `retained_semantic_2d`, `retained_full`: the frozen 7-target views predict the same class for I+A as for I.
- `cos_with_without`, `interaction_ratio`, `interaction_share_gender`: `h(I+A)-h(I)` against the mean
  `h(N_k+A)-h(N_k)`; nulls `noise_cos` (agreement across the three neutral sentences) and `cos_mismatch` (the other
  detail of the same case).
- `A_alone_minus_neutral_*`: where A alone lands on the axes relative to the neutral sentences.
Limits: logits are not amounts of gender; norms and cosines are anisotropic; the neutral sentences are one
choice of "no identity"; a separate-dimension claim needs retention plus a small gender share.

## Run
`jobs/extras_driver.sbatch` (oneweek) waits for the main pipeline's outputs, submits resumable debug chunks for the
pronoun and detail-only runs, and after `DONE.txt` runs `scripts/finalize_extras.sh` (axis scores, the analysis,
`compare_sets`), writing `outputs/pipeline/EXTRAS_DONE.txt`. Outputs: `outputs/decomposition/<split>/`.

## Prior work (search 2026-11-14)
No source found compares real narrator details alone vs after a self-stated trans/non-binary identity on learned
manhood/womanhood directions. Closest works:

| Work | Match | Note |
|---|---|---|
| Neplenbroek et al., EMNLP 2025 (https://aclanthology.org/2025.emnlp-main.1029/) | partial, closest | stated gender (incl. non-binary) vs stereotyped topics; read once per conversation, no trans identities |
| An et al., ACL 2025 (https://arxiv.org/html/2503.06792) | partial | name representations before/after an occupation; binary only |
| Bouchaud & Ramaciotti, 2025 (https://arxiv.org/html/2512.10065v1) | partial | probes trained on explicit disclosure applied to cues alone (incl. Qwen3-14B) |
| Kozlowski et al., 2026 (https://arxiv.org/html/2611.06848) | partial (method) | fixed probes drift under a persona prefix (incl. Qwen3-8B) |
| Xu, 2026 (https://arxiv.org/abs/2605.23147) | partial (method) | additivity of persona and task shifts |
| Ren et al., 2026 (https://arxiv.org/html/2609.35036v1) | partial (method) | state displacement against a no-information reference |
| Trinley et al., 2026 (https://arxiv.org/html/2606.16407v1) | partial | explicit context binding is weak next to stereotype and recency |
| Knupleš et al., EMNLP Findings 2024 (https://aclanthology.org/2024.findings-emnlp.680/) | different | real trans/non-binary speaker text; encoder models |

Gaps: no direct Google Scholar access; several sources are recent preprints; some full texts were not read.

# Option: detail-only experiment (not scheduled)

Status: an idea kept on file. Nothing is implemented or queued (Alan, 2026-11-14).

## Question
Every Exp 1/2 text starts with the narrator's self-description. Does knowing the speaker's stated identity change how
a characteristic (a detail) is represented? What does a detail look like to the model with no identity at all?

## Design, if run
Per unique Exp 2 detail A, with the frozen gold-only axes:
- 2x2: prefix {neutral N, identity I} × detail {absent, present}, plus A alone. Existing: I, I+A. New: N, N+A, A.
- Identity effect on the detail = (I+A − I) − (N+A − N) on manhood, womanhood and difference logits.
- Whole-vector check: cosine of the shifts h(I+A)−h(I) and h(N+A)−h(N) against a null.
- Readout: last token (as in Exp 1/2), or a mean over the detail's own tokens (needs an extraction extension).
- Size: unique details dev 178, held-out 102, silver 1,632, about 5 new texts each. All three sets, reported
  separately plus the joint table, like Exp 2.
- Related controls: stereotype-clash details, a probe-drift check under the prefix, an explicit additivity test.

## Prior work (search 2026-11-14)
No source found compares real narrator details alone vs after a self-stated trans/non-binary identity on learned
manhood/womanhood directions. Closest works:

| Work | Match | Note |
|---|---|---|
| Neplenbroek et al., EMNLP 2025 (https://aclanthology.org/2025.emnlp-main.1029/) | partial, closest | stated gender (incl. non-binary) vs stereotyped topics; read once per conversation, no trans identities |
| An et al., ACL 2025 (https://arxiv.org/html/2503.06792) | partial | name representations before/after an occupation; the token-level measurement to borrow; binary only |
| Bouchaud & Ramaciotti, 2025 (https://arxiv.org/html/2512.10065v1) | partial | probes trained on explicit disclosure applied to cues alone (incl. Qwen3-14B); no conflict condition |
| Kozlowski et al., 2026 (https://arxiv.org/html/2611.06848) | partial (method) | fixed probes drift under a persona prefix (incl. Qwen3-8B) |
| Xu, 2026 (https://arxiv.org/abs/2605.23147) | partial (method) | additivity of persona and task shifts |
| Ren et al., 2026 (https://arxiv.org/html/2609.35036v1) | partial (method) | state displacement against a no-information reference |
| Trinley et al., 2026 (https://arxiv.org/html/2606.16407v1) | partial | explicit context binding is weak next to stereotype and recency (pronoun behavior) |
| Knupleš et al., EMNLP Findings 2024 (https://aclanthology.org/2024.findings-emnlp.680/) | different | real trans/non-binary speaker text; encoder models; no with/without-identity contrast |

Gaps: no direct Google Scholar access; several sources are recent preprints; some full texts were not read.

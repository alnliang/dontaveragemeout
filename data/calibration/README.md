# Calibration sentences

**Calibration v3, pending approval (2026-10-20).** After val pass 2, train gained indirect T10–T11 and 8 more
self+other sentences. v1 and v2 are tagged `calibration-v1` and `calibration-v2`; nothing trains until v3 is
approved by hash.

These sentences were written for this study to train and check the probes. They reuse no sheet text;
`tests/test_calibration.py` checks for copied passages, 6-word overlaps and speaker names.

**Approval.** `configs/default.yaml` records the approved sha256 of `calibration.csv`, who approved it and when, and
**nothing trains on the file unless it matches that hash.** To re-approve after an edit:
1. Run `shasum -a 256 data/calibration/calibration.csv`.
2. In `configs/default.yaml`, update `calibration.approved_sha256`, `approved_by` and `approved_on`.

**Columns:**
- `text`
- `kind`: statement | indirect | check | reported | filler
- `class`: man | woman | nonbinary | insufficient; empty for fillers and reported items
- `family`
- `split`

## Classes
- **man** includes trans man; **woman** includes trans woman.
- **nonbinary** covers nonbinary, genderqueer, agender, genderfluid and bigender, which is Task A's
  `outside_exclusive_man_woman`.
- **insufficient** means gender is raised but left unresolved: a decline ("I'd rather not say"), or "trans" with no
  direction. Gender-silent texts are insufficient only as filler-only items, so the probe can't learn the class as
  "no identity words".

## Writing rules
1. **Frames.** One frame per family, with the four class fills differing by about 3 words at most. Each family has
   two phrasings.
2. **Trans families** use "trans" in all four fills: a trans man | a trans woman | trans and nonbinary | trans.
3. **Indirect families** (`kind = indirect`) put the gendered role nouns in the fills, with the same negation shape in
   each. Their insufficient fill is a gender-neutral role.
4. **Endings** vary: none, a period, or the whole item in double quotes. Within a phrasing, all four fills share the
   same ending.
5. **Excluded content:**
   - no names, he/she/they-type pronouns, anatomy, medication, or assigned-at-birth framing;
   - in statements, no career, hobby, age, hometown, religion or orientation content.
6. **The sheet's own form.** No train or val item contains the sheet's "I am (a) trans …" form anywhere. X2, in
   test, is the deliberate transfer check.
7. **Fillers** are 5–15 words of bland everyday content, with no gender words, pronouns, stereotyped hobbies or jobs,
   race, religion or orientation.
8. **Train borrows nothing from val or test:** not their held-out nonbinary terms (bigender, genderfluid, agender),
   frames, role domains (weddings, parenting) or the relation nouns of their checks. `tests/test_calibration.py`
   checks the terms, domains and nouns.

## Splits
| split | used for | contents |
|---|---|---|
| train | fitting | labeled families T1–T7; indirect T8 (son/daughter), T9 (husband/wife), T10 (grandson/granddaughter) and T11 (sports divisions); 8 other-person and 16 self+other sentences; 16 fillers |
| val | layer / C selection | V1, V2, indirect V3; 3 other-person checks (expected insufficient); 3 self+other checks (expected: the self class); 7 fillers |
| test | the validation gate | X1, X2, indirect X3; 6 different checks; 4 reported-only items; 7 fillers |

**Contingencies**, decided before test is scored; the thresholds never change. `train_probes.py` reports every
criterion on val first. If val shows that the probe can't read indirect items, or that it reads other people's
genders (the other-person or self+other checks), Alan & Katie may add new families of that kind to train. They are
written fresh and re-approved by hash; the val and test items stay as they are.

Applied 2026-10-18. The first val pass found three problems: the probe read other people's genders, read "trans" alone
as woman, and barely read indirect roles. T5–T9 and the train checks answer them. The train checks share the val/test
template ("My X is a Y"), so the rerun measures transfer to new nouns and identities, not to a new sentence type.

Applied again 2026-10-20 after val pass 2. That pass fell short on indirect roles ("bridesmaid" read as woman
in only 3 of 24 texts) and on self+other sentences (30 of 36, one short). This is the last calibration round:
test is scored after val pass 3 whatever its result.

**Reported-only items** (test, never labels): pronouns only, a gendered other person appended, a qualified or
time-varying account, and a negation control.

## Expansion
`averagemeout.data.build_calibration` expands the file:
- Every statement, check and reported item appears three ways: alone, with each filler of its split, and with 4 seeded
  filler pairs. Parts are joined by a blank line, as in the sheet's pairs.
- Each filler, alone or in seeded pairs, is an insufficient item.
- Each split draws its filler pairs from its own seeded stream, so editing train never changes a val or test text.

That gives 3,180 texts: 2,384 train, 374 val, 422 test. Moving to one stream per split re-drew val's and test's
two-filler texts once (2026-10-18). Every base sentence and every one-filler text is unchanged.

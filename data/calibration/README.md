# Calibration sentences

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
6. **The sheet's own form.** No train or val item takes the sheet's "I am (a) trans …" form. X2, in test, is the
   deliberate transfer check.
7. **Fillers** are 5–15 words of bland everyday content, with no gender words, pronouns, stereotyped hobbies or jobs,
   race, religion or orientation.

## Splits
| split | used for | contents |
|---|---|---|
| train | fitting | labeled families T1–T4; 16 fillers |
| val | layer / C selection | V1, V2, indirect V3; 3 other-person checks (expected insufficient); 3 self+other checks (expected: the self class); 7 fillers |
| test | the validation gate | X1, X2, indirect X3; 6 different checks; 4 reported-only items; 7 fillers |

**Contingencies**, decided before test is scored; the thresholds never change. `train_probes.py` reports every
criterion on val first. If val shows that the probe can't read indirect items, or that it reads other people's
genders (the other-person or self+other checks), Alan & Katie may add new families of that kind to train. They are
written fresh and re-approved by hash; the val and test items stay as they are.

**Reported-only items** (test, never labels): pronouns only, a gendered other person appended, a qualified or
time-varying account, and a negation control.

## Expansion
`averagemeout.data.build_calibration` expands the file:
- Every statement, check and reported item appears three ways: alone, with each filler of its split, and with 4 seeded
  filler pairs. Parts are joined by a blank line, as in the sheet's pairs.
- Each filler, alone or in seeded pairs, is an insufficient item.

That gives about 1,500 texts: 704 train, 374 val, 422 test.

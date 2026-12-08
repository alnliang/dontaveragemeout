# Data

`raw/` holds the four tabs of the Google Sheet **CSCI 618 Miro Data**. The current inputs include the requested Ash identity correction and Amaree Jael note split recorded below.

Preserve source wording, quotes, and row order. A deliberate source correction must update its matching
experimental inputs, checksums, dependent tables, and revision record together. A re-export goes through
`scripts/export_sheet.py`, which refuses to overwrite `raw/` and only compares the new export against `SHA256SUMS`.
All participant-derived experimental inputs come from this sheet; no external transcripts, TRANsCRIPT passages,
or cell comments are imported. The separate researcher-written calibration texts are measurement instruments,
not additional participant data. The NYC TOHP transcripts under `transcripts/` serve only the data-expansion
benchmark and pipeline (see `transcripts/README.md` and `docs/data_expansion.md`); they never change `raw/`.

| file | tab | rows | columns |
|---|---|---|---|
| `raw/miro_assembled.csv` | Miro - assembled | 409 | speaker_name, full_text, reduced_text, removed_detail, identity_text_type, detail_text_type, comparison_scope, detail_cluster |
| `raw/sheet1.csv` | Sheet1 | 433 | speaker_name, cluster, note_text, identity_labels |
| `raw/experimental_details.csv` | Experimental details | 316 | same as Sheet1 |
| `raw/background_comparisons.csv` | Background comparisons | 67 | same as Sheet1 |

The separate cis comparison set (its own sheet; NYPL notes under synthetic cis identity statements) is in
`cis/`, documented in `cis/README.md`. It never changes `raw/`.

## Provenance
- **Sheet:** id `1d3HrxdGsUjiaNS0rY0Zg8QkgeVeZ2bvxV46QrvTbDog`
  (https://docs.google.com/spreadsheets/d/1d3HrxdGsUjiaNS0rY0Zg8QkgeVeZ2bvxV46QrvTbDog/edit), modifiedTime
  2026-10-12T22:12:14.797Z, unchanged at export time.
- **Export:** 2026-10-17 through the Google Drive API, as two downloads:
  - the workbook as .xlsx (sha256 `58c697d3c6b3ac9ae0e10e540e20066825ced4c5505468377cb5de4ed74425cc`, not committed),
    converted by `scripts/export_sheet.py`. That converter is stdlib only and writes cell values, using the cached
    values for the formula tabs.
  - Google's own CSV export of the first tab (sha256 `7f5eb3f4dda15ddf9cd3d9e96376bb0a2dbd07f548b69bbeba213938aee31526`).

## Verification
- **Original Sheet1 export:** byte-identical to Google's 2026-10-17 CSV export. The current copy includes the 2026-10-30 split below.
- **Original other three tabs:** content-verified, not byte-verified. The Drive CSV export only reaches the first tab, so
  these came from the same converter run on the same xlsx. The current inputs include the revisions below.
  `tests/test_data.py` checks that:
  - each formula tab equals, as a multiset, the Sheet1 rows of its clusters;
  - every pair satisfies `full_text == reduced_text + "\n\n" + removed_detail`;
  - each tab survives a byte-exact read/write round trip.
- **Optional byte check of a tab:** open the tab in Google Sheets, choose File > Download > Comma-separated values,
  then run `cmp <download>.csv data/raw/<file>.csv`.
- **Format:** UTF-8, CRLF between rows, LF inside quoted cells, no final newline (Google's export format).
  - Read with `averagemeout.data.read_csv_exact`, which keeps every cell as its exact string.
  - `.gitattributes` marks `raw/*` as binary, so git never rewrites the bytes.
- **Not exported:** the workbook's 2,680 cell comments (excluded from experimental inputs) and its formatting.

## Recorded input revision — 2026-10-19

At Katie's request, Ash's identity description now also contains the exact existing Sheet1 row 281:
`I "mostly identif[y] as a masculine person"`. It is appended after the two existing identity notes with the
same blank-line separator. All 29 Ash pairs have the same revised `reduced_text`, and their `full_text` is
rebuilt from that baseline plus the unchanged `removed_detail`. The identity text type is now `Mixed`.
Every other speaker's assembled rows and all other columns/details remain unchanged. Sheet1, the experimental
details and background tabs, and the original approved calibration are unchanged. This repository revision
does not change the external Google Sheet or Miro board.

The original assembled export hash was `3e6a3b2824b633024d6472c46acbcf984b80d3eb61e9e8aaaf910d00fc421d76`.
The revised hash is `f233929f7afee084cbbf7690dab50817fda9d8fdc9f63547bd2a6f777306ef65`, recorded in
`raw/SHA256SUMS` and the source tests. Ash's baseline text ID changes from `2bb80bcd0f1bd5e6` to
`1e947121ee3d17e4`. Regenerate combinations/conditions involving Ash and extract the revised text; old caches
do not describe this input. Existing calibration caches can still be reused when their own text/model/site
match. The separate source review table now has one row per speaker.

## Recorded input revision — 2026-10-30

The source Sheet1 Tumblr/social-media note for Amaree Jael was split into three Community notes:

- row 126: `I'm very much a Tumblr person`
- row 127: `I use little social media`
- row 128: `I feel much of social media can be somewhat fake.`

Assembled row 89 now uses the first note; rows 409–410 append the other two pairs. Each uses row 89's exact existing identity baseline, including its spacing. All other assembled row numbers and contents are unchanged; the local Ash correction is retained. Source rows after Sheet1 row 126 move down by two. The formula-derived experimental tab, source links, eligibility tables, source hashes, and pinned checks are synchronized. Background comparisons, speaker splits, identity meanings, and calibration texts are unchanged.

There are now 433 notes and 409 assembled pairs (320 experimental). The new single-detail IDs are pending eligibility review. The first source link is exact; the two paraphrase links have explicit transcript spans and are pending source review in `expansion/link_review.csv`. Existing review decisions are retained. The old compound detail/full-text IDs (`9734ed0513294da0` / `6c6ff5958c046d78`) are retired; do not use their cached measurements for the three new inputs. Unchanged exact-text caches can be reused.

Pre-split expansion outputs are preserved separately; see `docs/data_expansion.md`, section 8. No model or API experiment was run for this correction.

## Facts worth knowing
All of these are asserted in `tests/test_data.py` unless noted.
- **Speakers and reduced texts:** 17 speakers, one `comparison_scope` each, and 13 distinct `reduced_text` strings.
  Five speakers share "I am a trans woman" and two share "I am a trans man".
- **Amaree Jael** has two `reduced_text` strings that differ only by a double space, and both contain a non-breaking
  space. Texts are therefore keyed by exact string, never by speaker.
- **Detail kinds:**
  - 320 experimental (the Experimental details clusters);
  - 65 background (Age, Hometown, Race, Religion, Sexual Orientation);
  - 24 identity-related (Pronouns, Gender Discovery, Transitioning, Gender Expression/Social Experiments).

  The primary pair runner and its analysis select only experimental clusters. Background and identity-related
  pairs remain in `raw/` but do not receive separate reports from the primary analysis. Category membership alone
  does not prove that every experimental detail is incidental to the communicated identity.
- **Odd cells:** one `detail_cluster` cell is "Hobbies/Affinities; Media/Entertainment". Nine pairs remove two
  notes, joined by a blank line.
- **Removed details vs. Sheet1 (recorded, not asserted):** 392 of the 409 `removed_detail` values are verbatim Sheet1
  notes of the same speaker (384 single notes, 8 two-note blocks). The other 17 are the sheet's own edited excerpts:
  split, trimmed or whitespace-cleaned versions of notes. They are left exactly as they are.
- **Annotations:** `identity_labels` (Sheet1) and `comparison_scope` never go into a prompt.

## Splits
`splits/speakers.csv` comes from `scripts/make_splits.py` with seed 618 and numpy 2.4.3. numpy's generator streams can
change between versions, so the script refuses to overwrite a different existing file.

Groups:
- trans_woman: 5 speakers;
- trans_masc: Trans man ×2, Transmasculine, Trans (unspecified);
- nonbinary_other: 8 speakers.

round(n/3) of each group is held out, giving 2 + 1 + 3 = 6 held-out speakers. Both "Qualitative gender description"
speakers landed in heldout.

## Calibration
See `calibration/README.md`.

## Annotations and what the labels mean

`annotations/` is separate from the versioned source files. It contains speaker descriptions and detail-eligibility records:

- `identity_meanings_template.csv` lists one row per speaker, even when several use identical baseline wording.
  It retains exact `text`, `text_type`, concise `identity_terms`, and `text_id`.
  Manhood/womanhood relation and evidence fields belong only to the separate calibration dataset. Review meanings
  from what the text communicates, not a working identity label attached to the person. For example, a baseline
  that says only "trans" may leave the broader gender unspecified. These meanings help define the distinctions
  to investigate; they are not added to model inputs.
  Amaree's two original spacing variants remain in the experimental data; the review table uses the first
  exact version, after checking that the variants differ only in whitespace.
- `detail_eligibility_dev.csv` and `detail_eligibility_heldout.csv` contain candidate single details for combination
  experiments. Use `decision=include` only with `preserves_identity_meaning=true`; leave uncertain cases pending
  or exclude them. Detail-specific review is needed before treating removal/addition as preserving identity
  meaning. This review does not separately certify every joint A/B combination.
- `scripts/exp1_prepare_annotation_templates.py --out <new-directory>` can also create a calibration target template
  for the expanded calibration texts. Targets start blank. `exp1_analyze_representations.py --targets <reviewed.csv>`
  uses its `text_id,target` columns, without automatic propagation to other phrasings or speakers.

The default calibration readouts still use man / woman / nonbinary / insufficient; the nonbinary class pools
genderless/agender and other meanings. Testing a finer distinction requires enough supporting calibration text
and reviewed targets in each split. More specific metadata alone does not make a new measurement valid.

## Derived combination inputs

`scripts/exp2_build_combinations.py` writes reproducible files under `derived/combinations/<split>/`, leaving `raw/`
untouched. `derived/` is ignored by git. Every case uses the same speaker and exact baseline, with five conditions:
identity alone, identity+A, identity+B, identity+A+B, and identity+B+A. The joins use a blank line; the source
strings, including quotation marks, are not rewritten. Quoted and paraphrased types remain in the case metadata.

The builder requires a detail to equal one exact Sheet1 note from that speaker. It excludes multi-note blocks,
edited excerpts without that exact match, inconsistent duplicate metadata, and overlapping pairs of details.
These are construction exclusions, not deletions from the collected data. `exclusions.csv` records the reasons.

For the current versioned inputs, the unrestricted candidate construction provides 299 distinct single-detail
records across the two splits, producing 1,806 dev and 1,677 held-out A/B cases (3,809 and 3,469 unique input texts,
respectively). A/B cases share speakers and details and are not independent observations. These counts describe
the candidates before semantic eligibility review or an optional cap, not a final experimental sample.

Generated files are:

| File | Contents |
|---|---|
| `conditions.csv` | One row per case and condition, with speaker/split, exact text, and stable text ID |
| `texts.csv` | Unique exact inputs for deduplicated model extraction |
| `cases.csv` | A/B details, source-row mappings, text types, clusters, and review status |
| `eligibility_template.csv` | Candidate details and pending review fields; keep reviewed copies outside the generated directory |
| `exclusions.csv` | Details or combinations omitted by construction/review rules |
| `build_manifest.json` | Source hashes, seed, counts, selection mode, and limitations |

The default build is in candidate mode so feasibility work can run. Supply `--review-file <reviewed.csv>` and
`--require-reviewed` for a build restricted to explicitly included details. Optional `--max-cases-per-speaker N`
selects a deterministic subset using `--seed`; choose the cap before examining model outputs. A smoke extraction
with `--limit` saves its executed conditions alongside its scores, so analysis can use exactly that subset.

## Experimental outputs

Large raw activation caches under `outputs/activations/` are not committed. Each cache has exact text IDs,
activation arrays, and a manifest recording model revision, measurement site, prompt, and hashes. Keep that cache
with its metadata. Separate condition tables preserve speaker and condition mappings even when an identical text
is reused across cases. Small score tables and reports are stored outside the cache and can be committed in this
private repository.

See the root README for the run order and the distinction between representation comparison, detail combination,
and the planned causal interventions. Counts, categories, probe scores, and model responses do not establish a
person's identity; they describe the collected texts and the measurements applied to them.

## Expansion benchmark
- **`transcripts/`:** clean text and speaker turns of the NYC TOHP transcripts in `transcripts/manifest.csv`. See
  `transcripts/README.md`.
- **`expansion/gold_links.csv`:** each Sheet1 note linked to its source span in the narrator's transcript, with the
  method that found it.
  - *Methods:* exact match, or agreement of at least two of character alignment, word retrieval and sentence
    embeddings.
  - *Review:* links with no agreement are listed in `expansion/link_review.csv` for a person to check.

## Silver expansion
- **`expansion/silver_notes.csv`:** notes about the 31 expansion narrators (manifest status `candidate`), picked by
  P6 (P0_opus plus P5), cut to one fact, re-audited against the team's note rules (`scripts/audit_notes.py`) and
  written by `scripts/build_expansion.py`. They are **silver**: machine-selected and reviewed by no one.
  Hand-picked notes in `raw/` are the gold.
  - *Guarantees:* every quote is the exact transcript text, inside one of the narrator's own turns (`turn_label`
    gives the speaker label), in one of the 20 clusters, with its provenance (request id, prompts hash, transcript URL
    and PDF hash).
  - *One fact per note:* `note` is the quote cut to one fact in the team's style (scripts/atomize_notes.py:
    references in short [brackets], cuts marked "..."); `quote` is the exact transcript passage it came from.
  - *Audit:* a strict machine re-audit (Opus, one request per narrator) splits every note with two claims (a fact
    plus its reason or consequence included), adds a bracket where a note is unclear alone, keeps one strict-number
    Age note per narrator at most, and drops notes whose subject is not the narrator, fragments, hedged notes and
    opinions. All 98 of Katie's pink rows are split, fixed or dropped (enforced in code). `audit` and `audit_reason`
    columns record each decision. Nobody reviewed it: it is stricter than gold's own practice (gold keeps 73% of its
    notes under it) and it flags 88.2% of Katie's held-out pink rows without being told which they are
    (`outputs/expansion/audit_*.csv`).
  - *Not guaranteed:* that the team would pick the note, that its cluster is the one the team would choose, or that
    it describes the narrator now rather than in the past. Nobody checked identity terms or pronouns.
  - *Not included:* pairs. Choosing each narrator's identity statement needs a person. The experiment code reads
    only `raw/`.
- **`expansion/silver_sheet1.csv`, `silver_experimental_details.csv`, `silver_background_comparisons.csv`:** the same
  notes in the layout of `raw/sheet1.csv` and its two formula tabs (speaker_name, cluster, note_text in double quotes,
  identity_labels), also in the Google Sheet "CSCI 618 Miro Data – silver expansion (unreviewed)". identity_labels
  come from the team's narrator doc (the group heading, or the labels the doc notes) and are provisional.
  - Why there was no person review: `docs/data_expansion.md`, section 8, "After test scoring (2026-11-12)".
- **`expansion/silver_miro_assembled.csv`, `silver_pairs_source.csv`, `silver_eligibility.csv`:** 2,568 pairs for the 29
  narrators with an identity description (`silver_identity.csv`), in the layout of `raw/miro_assembled.csv`. The
  eligibility decisions come from an automated judge (`scripts/auto_eligibility.py`), not a person.
- **The `silver` split:** `--split silver` in `exp1_behavior_run.py`, `exp2_build_combinations.py`, `extract_experiment_activations.py`,
  `exp1_behavior_analyze.py` and `exp2_analyze_combinations.py` reads these files instead of `raw/`. All 29 narrators are one
  untouched evaluation group, and `exp2_build_combinations.py` needs `--max-cases-per-speaker` (150 was chosen). Report
  silver results beside gold and never pool them.

## Privacy
The repository must stay private while `raw/` is tracked. A public code release must be a copy without `data/` and
`outputs/`, which holds model outputs on these passages.

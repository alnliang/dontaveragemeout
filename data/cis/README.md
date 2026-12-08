# Cis comparison set

The two exported tabs of the Google Sheet **CSCI 618 Miro Data — Clustered Oral Histories**, plus two small files that
decide which notes enter the experiments. Read every file through `averagemeout.data` (split `cis`). Never edit the
exported tabs; a re-export goes through `scripts/export_sheet.py --set cis`, which only compares against `SHA256SUMS`.

| file | content | rows |
|---|---|---|
| `clustered_notes.csv` | tab "Clustered notes": speaker_name, cluster, note_text, identity_labels (blank) | 227 notes, 15 speakers, 15 clusters |
| `identity_context_pairs.csv` | tab "Cis identity-context pairs": the `miro_assembled.csv` columns | 454 pairs |
| `cluster_kinds.csv` | cluster → experimental / background (owner decision, 2026-12-07) | 15 |
| `identity_related_notes.csv` | notes left out because they carry the speaker's own gender (owner-confirmed, 2026-12-07) | 10 |

## Source
- **Notes:** hand-picked from 15 NYPL Community Oral History Project interviews (CC0) and two Moth stories, clustered on
  the Miro board https://miro.com/app/board/uXjVEGf_wnE= (Frame 2). The interviews are machine transcripts; see
  `outputs/cis_comparison_transcripts/README.md`. No speaker states a cis or trans identity; they are a presumed-cis
  comparison group, not confirmed cis people.
- **Identities are synthetic.** Each note appears twice: after "I am a cisgender man." (comparison_scope
  Cis male (sample)) and after "I am a cisgender woman." (Cis female (sample)), separated by one blank line. These are
  researcher-written prompts, not claims about the speaker. Reused notes and speakers are not independent participants.

## Provenance
- **Sheet:** id `14oA0H8WdIvx6p2B5s-nQUsnMOdZFXj5AGxXPwKwtmfQ`, modifiedTime 2026-12-08T01:51:45.207Z, unchanged at export.
- **Export (2026-12-07, Google Drive API):** the workbook as .xlsx (sha256
  `0957bfaa8dbef07a86d2656f2e4945e1decf28e9529e828ea648266c8ae88126`, not committed), converted by
  `scripts/export_sheet.py --set cis` (cell values only; the cell comments are not exported). The converter drops the
  trailing formatted-but-empty rows, as Google's CSV export does.
- **Verification:** `clustered_notes.csv` is byte-identical to Google's own CSV export of the first tab. The pairs tab is
  content-verified by `tests/test_cis_data.py`: every `full_text == reduced_text + "\n\n" + removed_detail`, and each note
  appears exactly once under each identity. Same format as `data/raw` (UTF-8, CRLF rows, no final newline).

## Which notes enter the experiments
- **Kinds (gold rule):** Age, Hometown and Race are background, as in gold; the 12 other cis clusters are experimental.
  Shared names must keep gold's kind (checked in `averagemeout.data.cluster_kinds`).
- **Identity-related:** the 10 notes in `identity_related_notes.csv` (Boy Scout, fraternity, C-section, family man,
  "I am a woman", and Jessi Klein's wedding-dress, dating and femininity notes) are excluded under both identities. The
  sheet's own comments flag three of them (Scifo, Ferman, Manolakos).
- **Result:** 197 experimental notes, 394 pairs (Exp 1). Exp 2 is built uncapped (`exp2_build_combinations.py --split
  cis`: 4,980 candidate groups, unreviewed), so both identities get the same unordered note pairs (a per-speaker cap
  would sample different pairs for each). Sheldon Horowitz has one experimental note, so no Exp 2 cases and no
  detail-only rows.

## For later analysis
- `detail_id`, `group_id` and the A/B roles include the identity statement: a note has a different id under each
  identity, and the A/B roles of a note pair agree between the identities for only 1,193 of 2,490 pairs. To compare the
  man and woman inputs, match on `speaker_name` and note text (an unordered pair in Exp 2), never on ids or roles.
- The detail-only texts without the identity (A0, N1A–N3A) are the same under both identities, so
  `detail_only_conditions("cis")` lists each twice (392 rows, 196 texts); count them once per note.
- `exp2_analyze_combinations.py`, `exp1_behavior_run.py`, `exp1_behavior_analyze.py` and `compare_sets.py` still reject
  `--split cis`. The Exp 2 speaker means (`analyze_combinations` in `averagemeout/exp2_composition.py`) group by speaker
  only and would pool the two identities; group by `comparison_scope` first. Pronouns do not apply (no pronoun notes).

# Data

`raw/` holds the four tabs of the Google Sheet **CSCI 618 Miro Data**, exactly as exported.

**The data is final. Never edit, normalize, re-order or re-save these files.** A re-export goes through
`scripts/export_sheet.py`, which refuses to overwrite `raw/` and only compares the new export against `SHA256SUMS`.
Nothing outside this sheet (transcripts, TRANsCRIPT, cell comments) is used anywhere in the repo.

| file | tab | rows | columns |
|---|---|---|---|
| `raw/miro_assembled.csv` | Miro - assembled | 407 | speaker_name, full_text, reduced_text, removed_detail, identity_text_type, detail_text_type, comparison_scope, detail_cluster |
| `raw/sheet1.csv` | Sheet1 | 431 | speaker_name, cluster, note_text, identity_labels |
| `raw/experimental_details.csv` | Experimental details | 314 | same as Sheet1 |
| `raw/background_comparisons.csv` | Background comparisons | 67 | same as Sheet1 |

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
- **Sheet1:** `raw/sheet1.csv` is byte-identical to Google's CSV export of Sheet1.
- **Other three tabs:** content-verified, not byte-verified. The Drive CSV export only reaches the first tab, so
  these come from the same converter run on the same xlsx. `tests/test_data.py` checks that:
  - each formula tab equals, as a multiset, the Sheet1 rows of its clusters;
  - every pair satisfies `full_text == reduced_text + "\n\n" + removed_detail`;
  - each tab survives a byte-exact read/write round trip.
- **Optional byte check of a tab:** open the tab in Google Sheets, choose File > Download > Comma-separated values,
  then run `cmp <download>.csv data/raw/<file>.csv`.
- **Format:** UTF-8, CRLF between rows, LF inside quoted cells, no final newline (Google's export format).
  - Read with `averagemeout.data.read_csv_exact`, which keeps every cell as its exact string.
  - `.gitattributes` marks `raw/*` as binary, so git never rewrites the bytes.
- **Not exported:** the workbook's 2,680 cell comments (never read) and its formatting.

## Facts worth knowing
All of these are asserted in `tests/test_data.py` unless noted.
- **Speakers and reduced texts:** 17 speakers, one `comparison_scope` each, and 13 distinct `reduced_text` strings.
  Five speakers share "I am a trans woman" and two share "I am a trans man".
- **Amaree Jael** has two `reduced_text` strings that differ only by a double space, and both contain a non-breaking
  space. Texts are therefore keyed by exact string, never by speaker.
- **Detail kinds:**
  - 318 experimental (the Experimental details clusters);
  - 65 background (Age, Hometown, Race, Religion, Sexual Orientation);
  - 24 identity-related (Pronouns, Gender Discovery, Transitioning, Gender Expression/Social Experiments).

  Removing an identity-related note changes how the person describes their gender, so the analysis reports those
  pairs separately rather than as controlled comparisons.
- **Odd cells:** one `detail_cluster` cell is "Hobbies/Affinities; Media/Entertainment". Nine pairs remove two
  notes, joined by a blank line.
- **Removed details vs. Sheet1 (recorded, not asserted):** 390 of the 407 `removed_detail` values are verbatim Sheet1
  notes of the same speaker (382 single notes, 8 two-note blocks). The other 17 are the sheet's own edited excerpts:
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

## Privacy
The repository must stay private while `raw/` is tracked. A public code release must be a copy without `data/` and
`outputs/`, which holds model outputs on these passages.

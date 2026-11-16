# NYC Trans Oral History Project transcripts (expansion only)

These transcripts are used only by the data-expansion benchmark and pipeline (`docs/data_expansion.md`). They never
change `data/raw`, which remains the hand-picked gold standard.

- **Source:** transcript PDFs from https://nyctransoralhistory.org. The New York Public Library has dedicated them to
  the public domain under CC0. Suggested credit: "From The New York Public Library and the New York City Trans Oral
  History Project."
- **`manifest.csv`:** a snapshot (2026-10-20) of the team's "Dataset/affinity diagramming" list in the Project Ideas
  doc.
  - *Columns:* narrator, the doc's identity group, the config group, status, URL and the doc's note. After fetching,
    it also records the PDF's sha256, page count, turn counts and narrator word count.
  - *Status `gold`:* the 17 narrators already in `data/raw`.
  - *Status `candidate`:* narrators for the expansion. Joint interviews and narrators whose identity group isn't
    settled are marked.
  - *Status `skip`:* Spanish-language and translated interviews, a group memorial session, and broken links.
- **`text/<narrator>.txt`:** the interview body. Running page headers are removed, wrapped lines are rejoined, and
  each turn is written as `Label: spoken text`. Characters are otherwise as in the PDF.
- **`turns/<narrator>.csv`:** one row per turn: label, role (narrator, interviewer, or other speaker) and character
  offsets of the spoken text in the `.txt` file. Roles come from the cover's interviewer name and the narrator's
  name, tolerating the archive's spelling slips.
- **Rebuild:** `python scripts/fetch_transcripts.py` downloads the PDFs into the git-ignored `pdf/` folder and
  rewrites `text/`, `turns/` and the manifest's statistics.

"""Builds the silver notes of the notes data expansion: verbatim notes about the expansion narrators, machine-selected and unreviewed, kept apart from the hand-picked data in data/raw.
It belongs to the notes data expansion (silver notes from transcripts); see docs/data_expansion.md, section 8, "After test scoring (2026-11-12)".
It reads outputs/expansion/audited_notes_pass11.csv (the final audited notes, built from the gated picks of pipeline P6, which merges P0_opus and P5) and data/expansion/silver_human_edits.csv.
Every note is checked again: the quote must be exact transcript text inside one narrator turn, in a known cluster. Notes with transcript artifacts or listed in silver_excluded.csv are dropped.
It writes data/expansion/silver_notes.csv (one row per note with its source span, speaker label, runs that found it, and provenance) and three files in the hand-picked data's layout: silver_sheet1.csv, silver_experimental_details.csv and silver_background_comparisons.csv. No pairs are built, because choosing each narrator's identity statement needs a person, and nothing is ever written under data/raw.
The option --standard-only rewrites only the three layout files from an existing silver_notes.csv.

Names:
    PICKS: default input file of audited notes.
    OUT: default output file silver_notes.csv.
    HUMAN_EDITS: file of edits made by hand to the silver sheet, applied last.
    EXCLUDED: file of notes a person judged unclear alone or not a fact about the narrator.
    RAW: the hand-picked data folder, which this script refuses to write into.
    STANDARD: the column names of the hand-picked data's sheet.
    GROUP_LABELS: identity label for each group heading in the team's narrator doc.
    NOTE_LABELS: identity label for each note the doc gives a narrator.
"""
import argparse
import functools
import sys
from pathlib import Path

import pandas as pd

from averagemeout import collection as C
from averagemeout import data as D
from averagemeout import transcripts as T
from averagemeout.data import OUTPUTS, ROOT, file_sha256, read_csv_exact

sys.path.insert(0, str(Path(__file__).parent))
import atomize_notes as AT  # noqa: E402

PICKS = OUTPUTS / "expansion" / "audited_notes_pass11.csv"  # P6 atomized, audited, again (--pass2, --pass3), fillers removed (--fillers), identity clusters trimmed (--identity), character and list notes (--character), cluster trims (--clusters), duplicates (--dedupe), Gender Expression vs identity (--expression), Community (--community), Career/Work (--career)
OUT = C.EXP / "silver_notes.csv"
HUMAN_EDITS = C.EXP / "silver_human_edits.csv"  # Alan's edits of the silver sheet: final, applied last
RAW = ROOT / "data" / "raw"


@functools.cache
def turns(narrator):
    """Takes:
        narrator: the narrator's name.
    Returns:
        A table of that narrator's transcript turns (role, label, start, end), read once and cached.
    Purpose:
        Loads the turn table of one transcript.
    """
    return pd.read_csv(C.TDIR / "turns" / f"{T.slug(narrator)}.csv")


def turn_label(narrator, start, end):
    """Takes:
        narrator: the narrator's name.
        start: start position of the span in the transcript.
        end: end position of the span in the transcript.
    Returns:
        The speaker label (a string) of the narrator turn that holds the span.
    Purpose:
        Finds who is speaking at a given span.
    Errors:
        Raises ValueError if the span is not inside a narrator turn; the run stops.
    Variables:
        t: the narrator's turn table.
        hit: the narrator turns that hold the span.
    """
    t = turns(narrator)
    hit = t[(t["role"] == "narrator") & (t["start"] <= start) & (t["end"] >= end)]
    if hit.empty:
        raise ValueError(f"{narrator} {start}-{end} is not inside a narrator turn")
    return hit["label"].iat[0]


EXCLUDED = C.EXP / "silver_excluded.csv"  # notes a person judged unclear alone or not a fact about the narrator


def apply_human_edits(notes, edits):
    """Takes:
        notes: table of silver notes.
        edits: table of hand edits with narrator, cluster, old_note and new_note.
    Returns:
        A table of the notes with the edits applied and a fresh index.
    Purpose:
        Applies the final hand edits: each old note is dropped (new_note empty) or replaced by new_note. An edit whose result is already there is skipped.
    Errors:
        Raises SystemExit when an old note matches more than one note, or matches none and the edit's result is not already there; the run stops, so edits cannot silently stop applying.
    Variables:
        e: one edit as a dict.
        hit: which notes match the edit's old note.
        done: which notes already show the edit's result.
    """
    notes = notes.copy()
    for e in edits.fillna("").to_dict("records"):
        hit = (notes["narrator"] == e["narrator"]) & (notes["cluster"] == e["cluster"]) & (notes["note"] == e["old_note"])
        done = (notes["narrator"] == e["narrator"]) & (notes["note"] == e["new_note"]) if e["new_note"] else ~hit
        if hit.sum() == 0 and done.any() or hit.sum() == 0 and not e["new_note"]:
            continue  # the audit already reached the state Alan chose
        if hit.sum() != 1:
            raise SystemExit(f"human edit not applicable ({int(hit.sum())} matches): {e['narrator']}: {e['old_note']}")
        if e["new_note"]:
            notes.loc[hit, "note"] = e["new_note"]
        else:
            notes = notes[~hit]
    return notes.reset_index(drop=True)


def drop_unusable(notes):
    """Takes:
        notes: table of silver notes.
    Returns:
        The notes left after dropping the unusable ones, with a fresh index.
    Purpose:
        Drops notes that hold a transcript artifact ("[inaudible]") and notes listed in silver_excluded.csv (narrator, span and note). Prints how many were dropped for each reason.
    Variables:
        gone: which notes hold an artifact.
        listed: the table of excluded notes.
        key: the (narrator, start, end, note) of each excluded note.
        hit: which notes are on the excluded list.
        k: the key of one note.
    """
    gone = notes["note"].str.contains(r"\[inaudible\]", case=False, regex=True)
    listed = read_csv_exact(EXCLUDED)
    key = list(zip(listed["narrator"], listed["start"], listed["end"], listed["note"]))
    hit = pd.Series([k in set(key) for k in zip(notes["narrator"], notes["start"].astype(str), notes["end"].astype(str),
                                                 notes["note"].str.strip('"“” '))], index=notes.index)
    print(f"dropped {int(gone.sum())} notes with [inaudible] and {int(hit.sum())} of {len(listed)} listed in "
          f"{EXCLUDED.name}")
    return notes[~gone & ~hit].reset_index(drop=True)


def note_text(r):
    """Takes:
        r: one pick as a dict, with a quote and maybe a note.
    Returns:
        The note text as a string, without surrounding spaces or quote marks (the quote if there is no note).
    Purpose:
        Gets the plain text of a note.
    """
    return (r.get("note") or r["quote"]).strip().strip('"“”').strip()


def silver(picks):
    """Takes:
        picks: table of gated picks, all columns as strings, as read_csv_exact reads them.
    Returns:
        A table of silver notes, one row per pick, sorted by narrator and start.
    Purpose:
        Checks each pick again and turns it into a silver note with its source span, speaker label and provenance.
    Errors:
        Raises ValueError when a quote is not exact narrator-turn text, contains a transcript page header, or has an unknown cluster, or when a note fails the atomize_notes checks (exact, filler_cut, silent_cut); the run stops.
    Variables:
        manifest: transcript details per narrator.
        prompts: hash of the prompts file.
        rows: the finished note rows.
        r: one pick as a dict.
        start: start position of the quote in the transcript.
        end: end position of the quote in the transcript.
        note: the note text kept so far.
        before: the note before filler words were removed.
        checked: the note after the exactness check.
        why: reason a check failed, empty when it passed.
        final: the final note text.
        trimmed: the note after filler removal but before the identity trim.
        cluster: the note's cluster.
    """
    manifest = read_csv_exact(C.TDIR / "manifest.csv").set_index("narrator")
    prompts = file_sha256(C.PROMPTS)
    rows = []
    for r in picks.to_dict("records"):
        start, end = int(r["start"]), int(r["end"])
        if (C.transcript(r["narrator"])[0][start:end] != r["quote"] or r["cluster"] not in C.CLUSTERS
                or not C.in_narrator_turn(r["narrator"], start, end) or C.PAGE_HEADER.search(r["quote"])):
            raise ValueError(f"{r['narrator']} {start}-{end}: not an exact narrator-turn quote in a known cluster")
        note = r.get("note") or r["quote"]  # one-fact note from atomize_notes.py, else the whole quote
        if note != r["quote"]:
            before = r.get("note_before_fillers") or note  # pass 4 deletes spoken fillers from the checked note
            checked, why = AT.exact(before, r["quote"], C.transcript(r["narrator"])[0], 6)  # pass 3 allows six-word brackets
            if why:
                raise ValueError(f"{r['narrator']} {start}-{end}: note fails atomize_notes.check_note: {why}")
            note = checked
            final = note_text(r)
            trimmed = (r.get("note_before_trim") or final).strip().strip('"“”').strip()  # pass 5 trims after pass 4 cleans
            if before != trimmed:
                why = AT.filler_cut(checked, trimmed)
                if why:
                    raise ValueError(f"{r['narrator']} {start}-{end}: filler removal fails filler_cut: {why}")
                note = trimmed
            if trimmed != final:
                why = AT.silent_cut(trimmed, final)
                if why:
                    raise ValueError(f"{r['narrator']} {start}-{end}: identity trim fails silent_cut: {why}")
                note = final
        cluster = r.get("note_cluster") or r["cluster"]
        if cluster not in C.CLUSTERS:
            raise ValueError(f"{r['narrator']} {start}-{end}: unknown cluster {cluster!r}")
        rows.append(dict(narrator=r["narrator"], cluster=cluster, note=note,
                         atomized=r.get("atomized", ""), audit=r.get("audit", ""),
                         audit_reason=r.get("audit_reason", ""), quote=r["quote"], start=start, end=end,
                         turn_label=turn_label(r["narrator"], start, end), pipeline=r["pipeline"],
                         found_by=r.get("found_by") or r.get("models") or r.get("model", ""),
                         score=r["score"], request_id=r.get("request", ""), prompts_sha256=prompts,
                         transcript_url=manifest.at[r["narrator"], "url"],
                         pdf_sha256=manifest.at[r["narrator"], "pdf_sha256"]))
    return pd.DataFrame(rows).sort_values(["narrator", "start"], kind="stable").reset_index(drop=True)


STANDARD = ["speaker_name", "cluster", "note_text", "identity_labels"]  # data/raw/sheet1.csv's columns
# Identity labels from the team's narrator doc (Project Ideas, Dataset > affinity diagramming; in the manifest as
# doc_group and doc_note): the group heading, or the labels the doc notes for a narrator. For the 17 hand-picked
# narrators the team's final labels matched the heading for 8 and refined it for 9, so these are provisional.
GROUP_LABELS = {"nonbinary": "nonbinary", "trans women": "trans woman", "trans men": "trans man",
                "genderless": "genderless"}
NOTE_LABELS = {"genderfluid": "nonbinary; genderfluid", "Trans Non-binary": "trans non-binary",
               "Transmasc Non-binary": "transmasc non-binary",
               "said mostly transfemme but also nonbinary": "transfemme (mostly); nonbinary"}


def identity_labels(narrators):
    """Takes:
        narrators: set of narrator names.
    Returns:
        A dict from narrator to identity label text, taken from the team's narrator doc.
    Purpose:
        Finds a provisional identity label for each narrator from the doc's group heading or its note.
    Errors:
        Raises SystemExit if a doc note has no entry in NOTE_LABELS, so that a person decides how it reads.
    Variables:
        m: manifest rows of the given narrators that have a known group.
        unknown: doc notes with no label mapping.
        n: a narrator name.
        g: the narrator's doc group.
        note: the narrator's doc note.
    """
    m = read_csv_exact(C.TDIR / "manifest.csv")
    m = m[m["narrator"].isin(narrators) & m["doc_group"].isin(GROUP_LABELS)]
    unknown = sorted(set(m["doc_note"]) - set(NOTE_LABELS) - {""})
    if unknown:
        raise SystemExit(f"doc notes with no label mapping in build_expansion.NOTE_LABELS: {unknown}")
    return {n: NOTE_LABELS[note] if note else GROUP_LABELS[g] for n, g, note in zip(m["narrator"], m["doc_group"],
                                                                                    m["doc_note"])}


def standard(notes):
    """Takes:
        notes: table of silver notes.
    Returns:
        A table with the columns speaker_name, cluster, note_text and identity_labels, sorted by cluster, narrator and transcript order.
    Purpose:
        Puts the silver notes in the layout of the hand-picked notes (data/raw/sheet1.csv). The note text is in straight double quotes, as the team wrote verbatim notes.
    Errors:
        Raises SystemExit if a narrator has no identity label; the run stops.
    Variables:
        labels: identity labels by narrator.
        out: the table being built.
    """
    labels = identity_labels(set(notes["narrator"]))
    out = pd.DataFrame(dict(speaker_name=notes["narrator"], cluster=notes["cluster"],
                            note_text='"' + notes.get("note", notes["quote"]) + '"',
                            identity_labels=notes["narrator"].map(labels),
                            start=notes["start"].astype(int)))
    if out["identity_labels"].isna().any():
        raise SystemExit(f"no identity labels for {sorted(out.loc[out['identity_labels'].isna(), 'speaker_name'].unique())}")
    return out.sort_values(["cluster", "speaker_name", "start"], kind="stable")[STANDARD].reset_index(drop=True)


def write_standard(notes, folder):
    """Takes:
        notes: table of silver notes.
        folder: folder to write the three files into.
    Returns:
        Nothing.
    Purpose:
        Writes silver_sheet1.csv (every note) and the two splits by cluster kind, silver_experimental_details.csv and silver_background_comparisons.csv. Pairs (Miro - assembled) need a person, so none are built.
    Variables:
        tables: all notes in the hand-picked layout.
        kinds: the kind (experimental or background) of each note's cluster.
        name: file name stem of one output.
        part: the rows written to that file.
    """
    tables = standard(notes)
    kinds = tables["cluster"].map(D.cluster_kinds())
    for name, part in (("silver_sheet1", tables), ("silver_experimental_details", tables[kinds == "experimental"]),
                       ("silver_background_comparisons", tables[kinds == "background"])):
        write(part, Path(folder) / f"{name}.csv")
        print(f"{name}.csv: {len(part)} notes")


def check_narrators(picks):
    """Takes:
        picks: table of picks with a narrator column.
    Returns:
        Nothing.
    Purpose:
        Checks that the picks cover exactly the expansion narrators: no missing candidate, no gold or excluded narrator.
    Errors:
        Raises SystemExit if the narrators differ; the run stops and names the missing and extra ones.
    Variables:
        expected: the expansion narrators.
        got: the narrators found in the picks.
    """
    expected, got = set(C.narrators(["candidates"])), set(picks["narrator"])
    if got != expected:
        raise SystemExit(f"picks must cover exactly the {len(expected)} expansion narrators; missing "
                         f"{sorted(expected - got)}, not expansion narrators {sorted(got - expected)}. Finish "
                         f"the runs for every P6 input, then rerun picks")


def write(df, path):
    """Takes:
        df: table to save.
        path: file to write it to.
    Returns:
        Nothing.
    Purpose:
        Saves a table as CSV, never under data/raw.
    Errors:
        Raises SystemExit if the path is inside data/raw; nothing is written.
    """
    path = Path(path).resolve()
    if path == RAW.resolve() or RAW.resolve() in path.parents:
        raise SystemExit(f"refusing to write under data/raw: {path}")
    df.to_csv(path, index=False)


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing (the command line options come from sys.argv).
    Purpose:
        Builds the silver notes and the three layout files, or with --standard-only only the layout files.
    Variables:
        ap: the argument parser.
        args: the parsed command line options.
        notes: the silver notes.
        picks: the audited notes read from --picks.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--picks", type=Path, default=PICKS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--standard-only", action="store_true", help="only rewrite the layout files from --out")
    args = ap.parse_args()
    if args.standard_only:
        notes = read_csv_exact(args.out)
        return write_standard(notes, args.out.parent)
    picks = read_csv_exact(args.picks)
    check_narrators(picks)
    notes = drop_unusable(silver(picks))
    notes = apply_human_edits(notes, pd.read_csv(HUMAN_EDITS))
    write(notes, args.out)
    print(f"wrote {len(notes)} silver notes for {notes['narrator'].nunique()} narrators to {args.out}")
    write_standard(notes, args.out.parent)
    print(notes.groupby("cluster").size().sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()

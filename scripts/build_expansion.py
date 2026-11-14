"""The silver expansion (docs/data_expansion.md, section 8, "After test scoring (2026-11-12)"): verbatim notes about the
expansion narrators, machine-selected and unreviewed, kept apart from the hand-picked data in data/raw.

Reads the audited notes (outputs/expansion/audited_notes.csv: P6's atomic notes after scripts/audit_notes.py; the
audit columns are kept) built from P6's gated picks (P0_opus and P5 merged; run_collection.py picks --pipeline P6 --narrators candidates
--narrator-turns-only --out outputs/expansion/picks, after P0, P2, P3, P4 and P5 were built the same way) and writes
data/expansion/silver_notes.csv: one row per note with its source span, the speaker label of the narrator turn it sits
in, found_by (the runs that found it: P0_opus, P5 or both), and its provenance (pipeline, P0's request id when P0 found
it, prompts hash, transcript url and PDF hash). Every row
is checked again: the quote is the exact transcript text inside one narrator turn, in a known cluster. Also writes the
notes in the hand-picked data's own layout: silver_sheet1.csv, silver_experimental_details.csv and
silver_background_comparisons.csv (see standard()). No pairs are built: choosing each narrator's identity statement
needs a person. Never writes under data/raw. --standard-only rewrites just the three layout files from an existing
silver_notes.csv.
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
    return pd.read_csv(C.TDIR / "turns" / f"{T.slug(narrator)}.csv")


def turn_label(narrator, start, end):
    """The speaker label of the narrator turn holding (start, end)."""
    t = turns(narrator)
    hit = t[(t["role"] == "narrator") & (t["start"] <= start) & (t["end"] >= end)]
    if hit.empty:
        raise ValueError(f"{narrator} {start}-{end} is not inside a narrator turn")
    return hit["label"].iat[0]


EXCLUDED = C.EXP / "silver_excluded.csv"  # notes a person judged unclear alone or not a fact about the narrator


def apply_human_edits(notes, edits):
    """Alan's edits of the sheet are final: each old note is dropped (new_note empty) or replaced by new_note. An old
    note that is not found is an error, so the edits cannot silently stop applying."""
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
    """Notes without a usable fact: those holding a transcript artifact ("[inaudible]"), and those listed in
    silver_excluded.csv (narrator, span and note). (The notes, how many were dropped for each reason.)"""
    gone = notes["note"].str.contains(r"\[inaudible\]", case=False, regex=True)
    listed = read_csv_exact(EXCLUDED)
    key = list(zip(listed["narrator"], listed["start"], listed["end"], listed["note"]))
    hit = pd.Series([k in set(key) for k in zip(notes["narrator"], notes["start"].astype(str), notes["end"].astype(str),
                                                 notes["note"].str.strip('"“” '))], index=notes.index)
    print(f"dropped {int(gone.sum())} notes with [inaudible] and {int(hit.sum())} of {len(listed)} listed in "
          f"{EXCLUDED.name}")
    return notes[~gone & ~hit].reset_index(drop=True)


def note_text(r):
    return (r.get("note") or r["quote"]).strip().strip('"“”').strip()


def silver(picks):
    """The silver notes for gated picks (all columns as strings, as read_csv_exact reads them)."""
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
    """{narrator: identity labels from the team's narrator doc} for `narrators`; a doc note with no entry in
    NOTE_LABELS raises, so a person decides how it reads."""
    m = read_csv_exact(C.TDIR / "manifest.csv")
    m = m[m["narrator"].isin(narrators) & m["doc_group"].isin(GROUP_LABELS)]
    unknown = sorted(set(m["doc_note"]) - set(NOTE_LABELS) - {""})
    if unknown:
        raise SystemExit(f"doc notes with no label mapping in build_expansion.NOTE_LABELS: {unknown}")
    return {n: NOTE_LABELS[note] if note else GROUP_LABELS[g] for n, g, note in zip(m["narrator"], m["doc_group"],
                                                                                    m["doc_note"])}


def standard(notes):
    """The silver notes in the layout of the hand-picked notes (data/raw/sheet1.csv, the Sheet1 tab): speaker_name,
    cluster, note_text (the quote in straight double quotes, as the team wrote verbatim notes) and identity_labels
    (from the team's narrator doc; see identity_labels()). Sorted by cluster, narrator and transcript order."""
    labels = identity_labels(set(notes["narrator"]))
    out = pd.DataFrame(dict(speaker_name=notes["narrator"], cluster=notes["cluster"],
                            note_text='"' + notes.get("note", notes["quote"]) + '"',
                            identity_labels=notes["narrator"].map(labels),
                            start=notes["start"].astype(int)))
    if out["identity_labels"].isna().any():
        raise SystemExit(f"no identity labels for {sorted(out.loc[out['identity_labels'].isna(), 'speaker_name'].unique())}")
    return out.sort_values(["cluster", "speaker_name", "start"], kind="stable")[STANDARD].reset_index(drop=True)


def write_standard(notes, folder):
    """silver_sheet1.csv (every note) and the hand-picked data's two formula-tab splits by cluster kind:
    silver_experimental_details.csv and silver_background_comparisons.csv. Pairs (Miro - assembled) need a person."""
    tables = standard(notes)
    kinds = tables["cluster"].map(D.cluster_kinds())
    for name, part in (("silver_sheet1", tables), ("silver_experimental_details", tables[kinds == "experimental"]),
                       ("silver_background_comparisons", tables[kinds == "background"])):
        write(part, Path(folder) / f"{name}.csv")
        print(f"{name}.csv: {len(part)} notes")


def check_narrators(picks):
    """The picks must cover exactly the expansion narrators: no missing candidate, no gold or excluded narrator."""
    expected, got = set(C.narrators(["candidates"])), set(picks["narrator"])
    if got != expected:
        raise SystemExit(f"picks must cover exactly the {len(expected)} expansion narrators; missing "
                         f"{sorted(expected - got)}, not expansion narrators {sorted(got - expected)}. Finish "
                         f"the runs for every P6 input, then rerun picks")


def write(df, path):
    path = Path(path).resolve()
    if path == RAW.resolve() or RAW.resolve() in path.parents:
        raise SystemExit(f"refusing to write under data/raw: {path}")
    df.to_csv(path, index=False)


def main():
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

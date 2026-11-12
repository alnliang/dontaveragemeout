"""The silver expansion (docs/data_expansion.md, section 8, "After test scoring (2026-11-12)"): verbatim notes about the
expansion narrators, machine-selected and unreviewed, kept apart from the hand-picked data in data/raw.

Reads the gated picks of
    run_collection.py picks --pipeline P0 --model opus --narrators candidates --narrator-turns-only \
        --out outputs/expansion/picks
and writes data/expansion/silver_notes.csv: one row per note with its source span, the speaker label of the narrator
turn it sits in, and its provenance (pipeline, model, request id, prompts hash, transcript url and PDF hash). Every row
is checked again: the quote is the exact transcript text inside one narrator turn, in a known cluster. No pairs are
built: choosing each narrator's identity statement needs a person. Never writes under data/raw.
"""
import argparse
import functools
from pathlib import Path

import pandas as pd

from averagemeout import collection as C
from averagemeout import transcripts as T
from averagemeout.data import OUTPUTS, ROOT, file_sha256, read_csv_exact

PICKS = OUTPUTS / "expansion" / "picks" / "P0_opus.csv"
OUT = C.EXP / "silver_notes.csv"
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
        rows.append(dict(narrator=r["narrator"], cluster=r["cluster"], quote=r["quote"], start=start, end=end,
                         turn_label=turn_label(r["narrator"], start, end), pipeline=r["pipeline"], model=r["model"],
                         sample=r["sample"], request_id=r["request"], score=r["score"], prompts_sha256=prompts,
                         transcript_url=manifest.at[r["narrator"], "url"],
                         pdf_sha256=manifest.at[r["narrator"], "pdf_sha256"]))
    return pd.DataFrame(rows).sort_values(["narrator", "start"], kind="stable").reset_index(drop=True)


def check_narrators(picks):
    """The picks must cover exactly the expansion narrators: no missing candidate, no gold or excluded narrator."""
    expected, got = set(C.narrators(["candidates"])), set(picks["narrator"])
    if got != expected:
        raise SystemExit(f"picks must cover exactly the {len(expected)} expansion narrators; missing "
                         f"{sorted(expected - got)}, not expansion narrators {sorted(got - expected)}. Finish "
                         f"run_collection.py run --pipeline P0 --model opus --narrators candidates, then rerun picks")


def write(df, path):
    path = Path(path).resolve()
    if path == RAW.resolve() or RAW.resolve() in path.parents:
        raise SystemExit(f"refusing to write under data/raw: {path}")
    df.to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--picks", type=Path, default=PICKS)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    picks = read_csv_exact(args.picks)
    check_narrators(picks)
    notes = silver(picks)
    write(notes, args.out)
    print(f"wrote {len(notes)} silver notes for {notes['narrator'].nunique()} narrators to {args.out}")
    print(notes.groupby("cluster").size().sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()

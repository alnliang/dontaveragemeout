"""Build silver pairs, in the layout of data/raw/miro_assembled.csv, for the notes data expansion (docs/data_expansion.md, section 8).

It reads data/expansion/silver_identity.csv (each narrator's identity description, chosen by a person) and silver_notes.csv. It writes data/expansion/silver_miro_assembled.csv (the eight columns of miro_assembled.csv) with silver_pairs_source.csv beside it; row i of each describes the same pair. A pair is a narrator's identity description plus one of their other notes. Notes in the identity-description cluster, notes overlapping the description's spans, and narrators left out of silver_identity.csv make no pairs. Pairs are only candidates: scripts/auto_eligibility.py decides whether a detail is a fair test. Nothing is written under data/raw.

Names:
    COLUMNS: the columns of the pairs file.
    PAIRS: path of the pairs file.
    SOURCE: path of the source file.
    SKIP_CLUSTERS: note clusters that never make pairs.
"""
import sys
from pathlib import Path

import pandas as pd

from averagemeout import collection as C
from averagemeout import data as D
from averagemeout.data import read_csv_exact

COLUMNS = ["speaker_name", "full_text", "reduced_text", "removed_detail", "identity_text_type", "detail_text_type",
           "comparison_scope", "detail_cluster"]
PAIRS, SOURCE = C.EXP / "silver_miro_assembled.csv", C.EXP / "silver_pairs_source.csv"
SKIP_CLUSTERS = {"Identity Self-Description"}


def build(identity, notes):
    """Takes:
        identity: DataFrame of narrator identity descriptions with an included flag and spans.
        notes: DataFrame of silver notes with narrator, span, cluster and text.
    Returns:
        tuple (pairs, source) of DataFrames for the included narrators.
    Purpose:
        Pairs each included narrator's identity description with each of their other notes.
    Variables:
        rows: pair rows.
        src: source rows.
        kinds: detail kind per cluster.
        ident: one narrator's identity row.
        spans: identity span offsets.
        s: one span text.
        x: one offset text.
        n: one note row.
        detail: the quoted note.
    """
    rows, src = [], []
    kinds = D.cluster_kinds()
    for ident in identity[identity["included"] == "yes"].itertuples():
        spans = [tuple(int(x) for x in s.split("-")) for s in ident.spans.split(";")]
        for n in notes[notes["narrator"] == ident.narrator].itertuples():
            if n.cluster in SKIP_CLUSTERS or any(C.overlap((int(n.start), int(n.end)), s) for s in spans):
                continue
            detail = f'"{n.note}"'
            rows.append(dict(speaker_name=ident.narrator, full_text=f"{ident.identity_text}\n\n{detail}",
                             reduced_text=ident.identity_text, removed_detail=detail,
                             identity_text_type=ident.identity_text_type, detail_text_type="Quoted",
                             comparison_scope=ident.comparison_scope, detail_cluster=n.cluster))
            src.append(dict(speaker_name=ident.narrator, start=n.start, end=n.end, identity_spans=ident.spans,
                            detail_kind=kinds[n.cluster], request_id=n.request_id))
    return pd.DataFrame(rows, columns=COLUMNS), pd.DataFrame(src)


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing.
    Purpose:
        Reads the inputs, builds the pairs and writes the two output files.
    Errors:
        AssertionError if the output path is under data/raw; the run stops.
    Variables:
        identity: identity descriptions.
        notes: silver notes.
        pairs: pairs table.
        src: source table.
    """
    identity = read_csv_exact(C.EXP / "silver_identity.csv")
    notes = read_csv_exact(C.EXP / "silver_notes.csv")
    pairs, src = build(identity, notes)
    assert D.RAW.resolve() not in PAIRS.resolve().parents
    pairs.to_csv(PAIRS, index=False)
    src.to_csv(SOURCE, index=False)
    print(f"wrote {len(pairs)} pairs for {pairs['speaker_name'].nunique()} narrators")
    print(src["detail_kind"].value_counts().to_string())


if __name__ == "__main__":
    main()

"""This file checks the raw data files and their loaders in averagemeout/data.py, shared by Experiment 1 and Experiment 2.
The raw data are the hand-picked speaker texts and notes exported from the data sheet into data/raw.
The tests check the file hashes, the row counts, that saving gives back the same bytes, the speaker and detail structure, the speaker splits, and the text of one speaker whose identity uses three notes.
One test also renders every text in the model prompt templates with the local tokenizer.
Nothing is written to disk.
Names:
    EXPECTED_SHA256: the expected hash of each raw file.
    ROWS: the expected number of rows of each sheet tab.
"""

import collections
import hashlib
import re

import pytest

from averagemeout.data import (IDENTITY_RELATED, RAW, TABS, csv_bytes, detail_kind, load_config, load_notes,
                               load_pairs, load_prompts, load_splits, load_tab, select_experimental_pairs)

EXPECTED_SHA256 = {
    "sheet1.csv": "65038182c13850c44d10e63a51eec3cdbad8dff3bf9729e10add58149703f290",
    "miro_assembled.csv": "46c6474675d96b394149bd7aa8bfe013d880a3a2242323de315a0ed6c6102fad",
    "experimental_details.csv": "4447553754437f4865c5bfd74025059fbba44c312c84f671a2f19537bce3dddb",
    "background_comparisons.csv": "c8e6d38dccabf10147f37b0619e0f7c72b3174112896a36a681d202ef41a32aa",
}
ROWS = {"sheet1": 433, "miro_assembled": 409, "experimental_details": 316, "background_comparisons": 67}


# Takes:
#     df: a table.
# Returns:
#     A Counter of the table rows as tuples, so row order does not matter.
# Purpose:
#     Compares two tables as multisets of rows.
def rows(df):
    return collections.Counter(map(tuple, df.values.tolist()))


# Checks that the raw files match the hashes in SHA256SUMS and the expected hashes in this file.
def test_sha256sums():
    sums = {name: h for h, name in (line.split("  ") for line in (RAW / "SHA256SUMS").read_text().splitlines())}
    assert sums == EXPECTED_SHA256
    for name, h in sums.items():
        assert hashlib.sha256((RAW / name).read_bytes()).hexdigest() == h


# Checks that each tab has the expected row count and that writing it back gives the exact bytes of the raw file.
def test_round_trip_and_row_counts():
    for name in TABS:
        df = load_tab(name)
        assert len(df) == ROWS[name]
        assert csv_bytes([list(df.columns), *df.values.tolist()]) == (RAW / f"{name}.csv").read_bytes()


# Checks that there are 17 speakers with one scope each, the reduced texts are as expected, and the one speaker with two variants differs only in spacing.
def test_speakers_and_reduced_texts():
    pairs = load_pairs()
    scopes = pairs.groupby("speaker_name")["comparison_scope"].nunique()
    assert len(scopes) == 17 and (scopes == 1).all()
    assert set(load_notes()["speaker_name"]) == set(scopes.index)
    assert pairs["reduced_text"].nunique() == 13
    reduced = pairs.groupby("speaker_name")["reduced_text"].unique()
    multi = reduced[reduced.map(len) > 1]
    assert list(multi.index) == ["Amaree Jael"]
    a, b = multi.iloc[0]
    assert a != b and re.sub(r"\s+", " ", a) == re.sub(r"\s+", " ", b) and "\xa0" in a and "\xa0" in b


# Checks that each full text is the reduced text, a blank line and the removed detail, and that only nine removed details hold two notes.
def test_prefix_invariant_and_two_note_removals():
    p = load_pairs()
    assert (p["full_text"] == p["reduced_text"] + "\n\n" + p["removed_detail"]).all()
    assert p["removed_detail"].str.contains("\n\n").sum() == 9
    assert not load_notes()["note_text"].str.contains("\n\n").any()


# Checks that the formula tabs hold exactly the sheet rows of their clusters, and that the remaining rows are the identity clusters.
def test_formula_tabs_equal_sheet1_rows_of_their_clusters():
    notes, covered = load_notes(), set()
    for name, n_clusters in (("experimental_details", 10), ("background_comparisons", 5)):
        tab = load_tab(name)
        clusters = set(tab["cluster"])
        covered |= clusters
        assert len(clusters) == n_clusters
        assert rows(tab) == rows(notes[notes["cluster"].isin(clusters)])
    rest = notes[~notes["cluster"].isin(covered)]
    assert len(rest) == 50 and set(rest["cluster"]) == {"Identity Self-Description", *IDENTITY_RELATED}


# Checks the number of experimental, background and identity-related details, and that an unknown cluster raises ValueError.
def test_detail_kinds():
    clusters = load_pairs()["detail_cluster"]
    kinds = collections.Counter(clusters.map(detail_kind))
    assert kinds == {"experimental": 320, "background": 65, "identity_related": 24}
    assert clusters.str.contains("; ").sum() == 1
    with pytest.raises(ValueError):
        detail_kind("Not A Cluster")


# Checks the cis split: background clusters and the 10 identity-related notes are left out (both identities), all
# 15 speakers are in the one split "cis", and the cis kinds file leaves the gold selection at its 320 pairs.
def test_cis_selection():
    pairs = load_pairs("cis")
    kept = select_experimental_pairs(pairs)
    assert (len(pairs), len(kept)) == (454, 394)
    assert not kept["detail_cluster"].isin(["Age", "Hometown", "Race"]).any()
    assert "I'm a family man" not in set(kept["removed_detail"])
    assert set(load_splits("cis")["split"]) == {"cis"} and len(load_splits("cis")) == 15
    assert len(select_experimental_pairs(load_pairs())) == 320


# Checks that each speaker is in one split, the held-out group counts are as expected, and the groups match the config.
def test_speaker_splits():
    splits, cfg = load_splits(), load_config()
    assert splits["speaker_name"].is_unique and set(splits["split"]) == {"dev", "heldout"}
    held = splits[splits["split"] == "heldout"].groupby("group").size().to_dict()
    assert held == {"nonbinary_other": 3, "trans_masc": 1, "trans_woman": 2}
    assert all(cfg["speakers"][n]["group"] == g for n, g in zip(splits["speaker_name"], splits["group"]))


# Checks that every sheet text renders in every prompt template, with the message ending before the prompt ends.
def test_every_sheet_text_renders():
    from averagemeout import model as M
    cfg, prompts = load_config(), load_prompts()
    tok = M.load_tokenizer(cfg, local_files_only=True)
    pairs = load_pairs()
    templates = [M.BARE, *(prompts[k] for k in ("identity_interpretation", "evidence_standard", "evidence_aware", "summary"))]
    for text in dict.fromkeys([*pairs["reduced_text"], *pairs["full_text"]]):
        for template in templates:
            r = M.render(tok, template, text, cfg)
            assert r["message_end"] < r["prompt_end"]


# Checks that the identity text of the speaker Ash is made of all three collected self-description notes, in order, for every row.
def test_ash_identity_uses_all_three_collected_self_description_notes():
    notes = load_notes()
    source = notes[(notes.speaker_name == "Ash") & (notes.cluster == "Identity Self-Description")]
    assert len(source) == 3
    assert source.iloc[-1].note_text == 'I "mostly identif[y] as a masculine person"'
    expected = "\n\n".join(source.note_text)
    ash = load_pairs().loc[lambda f: f.speaker_name == "Ash"]
    assert len(ash) == 29
    assert ash.reduced_text.eq(expected).all()
    assert ash.identity_text_type.eq("Mixed").all()
    assert (ash.full_text == expected + "\n\n" + ash.removed_detail).all()

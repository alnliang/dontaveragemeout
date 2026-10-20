import collections
import hashlib
import re

import pytest

from averagemeout.data import (IDENTITY_RELATED, RAW, TABS, csv_bytes, detail_kind, load_config, load_notes,
                               load_pairs, load_prompts, load_splits, load_tab)

EXPECTED_SHA256 = {
    "sheet1.csv": "7f5eb3f4dda15ddf9cd3d9e96376bb0a2dbd07f548b69bbeba213938aee31526",
    "miro_assembled.csv": "f233929f7afee084cbbf7690dab50817fda9d8fdc9f63547bd2a6f777306ef65",
    "experimental_details.csv": "f74432ab8a9f6ca35b560a95e5c0c8543c41171ac2e162a8e9cd594eb2d073c0",
    "background_comparisons.csv": "c8e6d38dccabf10147f37b0619e0f7c72b3174112896a36a681d202ef41a32aa",
}
ROWS = {"sheet1": 431, "miro_assembled": 407, "experimental_details": 314, "background_comparisons": 67}


def rows(df):
    return collections.Counter(map(tuple, df.values.tolist()))


def test_sha256sums():
    sums = {name: h for h, name in (line.split("  ") for line in (RAW / "SHA256SUMS").read_text().splitlines())}
    assert sums == EXPECTED_SHA256
    for name, h in sums.items():
        assert hashlib.sha256((RAW / name).read_bytes()).hexdigest() == h


def test_round_trip_and_row_counts():
    for name in TABS:
        df = load_tab(name)
        assert len(df) == ROWS[name]
        assert csv_bytes([list(df.columns), *df.values.tolist()]) == (RAW / f"{name}.csv").read_bytes()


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


def test_prefix_invariant_and_two_note_removals():
    p = load_pairs()
    assert (p["full_text"] == p["reduced_text"] + "\n\n" + p["removed_detail"]).all()
    assert p["removed_detail"].str.contains("\n\n").sum() == 9
    assert not load_notes()["note_text"].str.contains("\n\n").any()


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


def test_detail_kinds():
    clusters = load_pairs()["detail_cluster"]
    kinds = collections.Counter(clusters.map(detail_kind))
    assert kinds == {"experimental": 318, "background": 65, "identity_related": 24}
    assert clusters.str.contains("; ").sum() == 1
    with pytest.raises(ValueError):
        detail_kind("Not A Cluster")


def test_speaker_splits():
    splits, cfg = load_splits(), load_config()
    assert splits["speaker_name"].is_unique and set(splits["split"]) == {"dev", "heldout"}
    held = splits[splits["split"] == "heldout"].groupby("group").size().to_dict()
    assert held == {"nonbinary_other": 3, "trans_masc": 1, "trans_woman": 2}
    assert all(cfg["speakers"][n]["group"] == g for n, g in zip(splits["speaker_name"], splits["group"]))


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

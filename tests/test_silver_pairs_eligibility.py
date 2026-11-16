"""Checks the silver pairs and the automatic eligibility decisions for the notes data expansion (silver notes from transcripts).

This file belongs to the notes data expansion. It checks that decisions are read from model answers correctly,
that the silver pair table has the same layout as the hand-picked one and lines up with its source file, and that
the eligibility table covers every pair and excludes identity clusters. It reads the real files in data/expansion
and writes nothing.

Names:
    EXP: the folder with the expansion data.
    GOLD_COLS: the column names of the hand-picked pair table.
"""
import pandas as pd

from averagemeout.data import ROOT
import sys
sys.path.insert(0, str(ROOT / "scripts"))
import auto_eligibility as AE  # noqa: E402

EXP = ROOT / "data" / "expansion"
GOLD_COLS = list(pd.read_csv(ROOT / "data" / "raw" / "miro_assembled.csv", nrows=0).columns)


def test_decisions_takes_the_first_answer_and_skips_unanswered():
    """Checks that decisions are taken from the first answer for each detail and that requests with no parsed answer are skipped."""
    reqs = [{"id": "a"}, {"id": "b"}]
    resp = [{"id": "a", "parsed": {"details": [{"id": "k1", "decision": "include", "reason": "r"}]}},
            {"id": "b", "parsed": None}]
    assert AE.decisions(reqs, resp) == {"k1": ("include", "r")}


def test_silver_pairs_have_the_gold_layout_and_aligned_source():
    """Checks that silver pairs have the hand-picked column layout, line up with the source file, are quoted, and contain no identity self-description."""
    pairs = pd.read_csv(EXP / "silver_miro_assembled.csv")
    src = pd.read_csv(EXP / "silver_pairs_source.csv")
    assert list(pairs.columns) == GOLD_COLS
    assert len(pairs) == len(src)
    assert (pairs["speaker_name"].values == src["speaker_name"].values).all()
    assert (pairs["detail_text_type"] == "Quoted").all()
    assert not (pairs["detail_cluster"] == "Identity Self-Description").any()


def test_eligibility_covers_every_pair_and_excludes_identity_clusters():
    """Checks that eligibility covers every pair, rule decisions are all excludes, and identity-related clusters are never included."""
    src = pd.read_csv(EXP / "silver_pairs_source.csv")
    pairs = pd.read_csv(EXP / "silver_miro_assembled.csv")
    el = pd.read_csv(EXP / "silver_eligibility.csv")
    assert len(el) == len(pairs)
    assert set(el["decision"]) <= {"include", "exclude", "pending"}
    ruled = el[el["decided_by"] == "rule"]
    assert (ruled["decision"] == "exclude").all()
    assert not (el[el["detail_cluster"].isin(["Pronouns", "Transitioning"])]["decision"] == "include").any()

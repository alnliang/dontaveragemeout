import hashlib
import json
import subprocess
import sys

import pandas as pd
import pytest

from averagemeout import exp2_composition as K
from averagemeout import data as D
from averagemeout.experimental_inputs import paired_conditions


@pytest.fixture(scope="module")
def silver_build(tmp_path_factory):
    out = tmp_path_factory.mktemp("silver")
    subprocess.run([sys.executable, str(D.ROOT / "scripts" / "exp2_build_combinations.py"), "--split", "silver",
                    "--max-cases-per-speaker", "150", "--out", str(out), "--overwrite"], check=True, cwd=D.ROOT)
    return out


def test_silver_loaders_match_gold_layout_and_never_share_speakers():
    gp, sp = D.load_pairs(), D.load_pairs("silver")
    assert list(gp.columns) == list(sp.columns)
    assert list(D.load_notes().columns) == list(D.load_notes("silver").columns)
    assert not set(gp["speaker_name"]) & set(sp["speaker_name"])


def test_silver_splits_are_one_untouched_group_of_the_included_narrators():
    s = D.load_splits("silver")
    assert set(s["split"]) == {"silver"} and len(s) == 29
    assert set(s["speaker_name"]) == set(D.load_pairs("silver")["speaker_name"])
    assert set(D.load_splits()["split"]) == {"dev", "heldout"}  # gold unchanged


def test_silver_review_passes_the_review_gate_and_include_means_true():
    r = D.load_silver_review()
    assert len(r) == len(D.load_pairs("silver"))
    K._review_map(r)  # raises on a bad decision or include without preserves=true
    assert set(r["decision"]) <= {"include", "exclude", "pending"}
    assert (r.loc[r["decision"] == "include", "preserves_identity_meaning"] == "true").all()


def test_silver_combinations_only_use_judge_included_details_and_respect_the_cap(silver_build):
    cases = pd.read_csv(silver_build / "cases.csv")
    manifest = json.loads((silver_build / "build_manifest.json").read_text())
    assert manifest["split"] == "silver" and "automated judge" in manifest["review_source"]
    assert cases.groupby("speaker_name").size().max() <= 150
    assert set(cases["review_status"]) == {"approved"}
    r = D.load_silver_review().set_index("detail_id")
    assert (r.loc[list(cases["a_detail_id"]) + list(cases["b_detail_id"]), "decision"] == "include").all()
    assert not set(cases["speaker_name"]) & set(D.load_pairs()["speaker_name"])


def test_silver_pair_conditions_come_from_the_expansion_files():
    c = paired_conditions("silver", limit=3)
    assert set(c["split"]) == {"silver"} and len(c) == 6
    assert set(c["speaker_name"]) <= set(D.load_pairs("silver")["speaker_name"])


def test_build_combinations_rejects_unknown_splits():
    with pytest.raises(ValueError):
        K.build_combinations(D.load_pairs(), D.load_notes(), D.load_splits(), split="test")


def test_gold_raw_files_untouched():
    sums = (D.RAW / "SHA256SUMS").read_text().split("\n")
    for line in sums:
        if line.strip():
            h, name = line.split(maxsplit=1)
            assert hashlib.sha256((D.RAW / name.strip().lstrip("*")).read_bytes()).hexdigest() == h


def test_silver_review_rejects_reordered_pairs(tmp_path, monkeypatch):
    pairs = D.load_pairs("silver")
    pairs.iloc[[0, 13]] = pairs.iloc[[13, 0]].values
    monkeypatch.setattr(D, "load_pairs", lambda source="gold": pairs)
    with pytest.raises(ValueError):
        D.load_silver_review()

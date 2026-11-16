"""Checks the scoring and comparison tools for the notes data expansion (silver notes from transcripts).

This file belongs to the notes data expansion. It builds small invented tables of hand-picked notes
and pipeline picks, then checks the cluster agreement, the run comparisons, the results by identity
group and the blind check that hides which run found each passage. It reads the real narrator
manifest once and writes only to temporary folders. No model is called.

Names:
    A, B, X: the first three note cluster names from the collection module.
"""
import csv
import importlib.util
import sys

import pandas as pd
import pytest

from averagemeout import collection as C

A, B, X = C.CLUSTERS[0], C.CLUSTERS[1], C.CLUSTERS[2]


def script(name):
    """Takes:
        name: file stem of a script inside the repository scripts folder.
    Returns:
        The loaded module object for that script.
    Purpose:
        Loads a script by path so its functions can be called in tests.
    Variables:
        spec: import spec built from the script path.
        module: the new module made from the spec and executed.
    """
    sys.path.insert(0, str(C.ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, C.ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gold():
    """Takes:
        Nothing.
    Returns:
        A DataFrame of four invented hand-picked notes for one narrator, with clusters A, B, X and A.
    Purpose:
        Gives tests a small set of gold notes with known spans.
    Variables:
        r: sheet row number of a note.
        c: cluster of the note.
        s: start position of the note in the transcript.
    """
    return pd.DataFrame([dict(sheet_row=r, narrator="N", cluster=c, note_text=f"note {r}", start=s, end=s + 10,
                              status="linked") for r, c, s in ((1, A, 0), (2, B, 100), (3, X, 200), (4, A, 300))])


def picks(rows):
    """Takes:
        rows: list of (start, end, cluster, score) tuples.
    Returns:
        A DataFrame of picks for one narrator with those spans, clusters and scores.
    Purpose:
        Builds an invented pipeline picks table.
    Variables:
        s: start position of a pick.
        e: end position of a pick.
        c: cluster of a pick.
        sc: score of a pick.
    """
    return pd.DataFrame([dict(narrator="N", start=s, end=e, cluster=c, score=sc, sample=0, quote="q")
                         for s, e, c, sc in rows])


def test_cluster_agreement_uses_the_best_pick_for_each_note_the_run_found():
    """Checks that cluster agreement scores the highest-scored pick for each note the run found and ignores missed notes."""
    ev = script("evaluate_collection")
    # note 1: two picks, the higher-scored one says A; note 2: picked as A (wrong); note 3 found only by the judge;
    # note 4: missed, so not counted
    p = picks([(0, 10, A, 0.9), (0, 10, B, 0.2), (100, 110, A, 0.8), (500, 520, X, 0.7), (600, 610, B, 0.1)])
    got = ev.clusters(p, gold(), judged={("N", 500, 520, 3)})
    assert got["matched_notes"] == 3
    assert got["accuracy"] == pytest.approx(2 / 3)
    assert got["confusion"].loc[B, A] == 1


def test_comparisons_test_the_top_run_against_each_other_run():
    """Checks that the top run is compared with every other run and that differences, the 5-point flag and Holm-adjusted p values are right."""
    ev = script("evaluate_collection")
    rows = [dict(run=run, narrator=f"N{i}", semantic_recall=base + 0.01 * i)
            for run, base in (("P5", 0.8), ("P1", 0.5), ("P4", 0.78)) for i in range(6)]
    out = ev.comparisons(pd.DataFrame(rows)).set_index("run")
    assert set(out["top"]) == {"P5"} and set(out.index) == {"P1", "P4"}
    assert out.loc["P1", "difference"] == pytest.approx(0.3) and not out.loc["P1", "within_5_points"]
    assert out.loc["P4", "within_5_points"]
    assert (out["p_holm"] >= out["p"]).all() and out.loc["P1", "p"] < 0.05


def test_results_by_identity_group_average_over_narrators():
    """Checks that results by identity group average over narrators, not notes."""
    ev = script("evaluate_collection")
    manifest = pd.read_csv(C.ROOT / "data" / "transcripts" / "manifest.csv")
    gold_rows = manifest[manifest["status"] == "gold"]
    n1, n2 = gold_rows.groupby("group")["narrator"].first().iloc[:2]
    first = pd.DataFrame([dict(run="P5", narrator=n1, notes=10, semantic_recall=0.5, strict_recall=0.2),
                          dict(run="P5", narrator=n2, notes=30, semantic_recall=0.9, strict_recall=0.6)])
    out = ev.by_group(first)
    assert len(out) == 2 and set(out["narrators"]) == {1} and set(out["semantic_recall"]) == {0.5, 0.9}


def test_blind_check_hides_sources_and_scores_against_hand_picked_controls(tmp_path, monkeypatch):
    """Checks that the blind sheet hides which run found each passage, includes hand-picked controls, and scores answers per source."""
    bc = script("blind_check")
    monkeypatch.setattr(bc.EV, "PICKS", tmp_path)
    # P5's picks at 0-10 and 300-310 match notes; the others are pipeline-only. P3 shares the span 400-420.
    picks([(0, 10, A, 0.9), (300, 310, A, 0.8), (400, 420, B, 0.7), (450, 460, X, 0.6), (700, 720, A, 0.5)]).assign(
        sample=0).to_csv(tmp_path / "P5.csv", index=False)
    picks([(400, 420, B, 0.9), (800, 820, A, 0.5)]).to_csv(tmp_path / "P3.csv", index=False)
    sheet, key = bc.build(["P5", "P3"], gold(), {("P5", 0): {("N", 450, 460, 3)}}, per_run=40, controls=2)
    assert list(sheet.columns) == ["item", "narrator", "start", "end", "include", "cluster"]
    spans = dict(zip(zip(key["start"], key["end"]), key["source"]))
    assert spans[(400, 420)] in ("P5,P3", "P3,P5") and (450, 460) not in spans and (0, 10) not in spans
    assert (key["source"] == "hand-picked").sum() == 2 and len(key) == 5  # 400-420, 700-720, 800-820 + 2 notes
    answers = {(400, 420): ("y", B), (700, 720): ("n", ""), (800, 820): ("y", X)}
    sheet = sheet.astype(str)
    for i, r in key.iterrows():
        inc, clu = answers.get((r["start"], r["end"]), ("y", r["source_cluster"]))
        sheet.loc[i, ["include", "cluster"]] = inc, clu
    out = bc.score(sheet, key.astype(str)).set_index("source")
    assert out.loc["hand-picked", "rate"] == 1.0
    assert out.loc["P5", "rate"] == 0.5 and out.loc["P5", "passes_0_8x"] == "False"
    assert out.loc["P3", "rate"] == 1.0 and out.loc["P3", "same_cluster"] == 0.5


def test_blind_check_answers_are_read_by_cluster_number_or_name(tmp_path, monkeypatch):
    """Checks that blind check answers are read by cluster number or name and that an unknown cluster stops the run with SystemExit."""
    rs = script("review_sheets")
    monkeypatch.setattr(rs, "EXP", tmp_path)
    pd.DataFrame([dict(item=str(i), narrator="N", start="0", end="5", include="", cluster="") for i in (1, 2, 3)]).to_csv(
        tmp_path / "blind_check.csv", index=False)
    rows = [["→ Include? y", ""], ["→ Which cluster? 2", ""], ["ID", "1"],
            ["→ Include? y/n", "y"], ["→ Which cluster?", A.upper()], ["ID", "2"],
            ["→ Include? n", ""], ["→ Which cluster?", ""], ["ID", "3"]]
    export = tmp_path / "export.csv"
    csv.writer(open(export, "w", encoding="utf-8", newline=""), lineterminator="\n").writerows(rows)
    rs.apply("blind", export)
    got = pd.read_csv(tmp_path / "blind_check.csv", dtype=str, keep_default_na=False)
    assert got["include"].tolist() == ["y", "y", "n"] and got["cluster"].tolist() == [B, A, ""]
    rows[1] = ["→ Which cluster? nonsense", ""]
    csv.writer(open(export, "w", encoding="utf-8", newline=""), lineterminator="\n").writerows(rows)
    with pytest.raises(SystemExit, match="aren't on the list"):
        rs.apply("blind", export)

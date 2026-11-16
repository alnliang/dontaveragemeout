"""Checks the person-label fallback for the judge step of the notes data expansion (silver notes from transcripts).

This file belongs to the notes data expansion. A model judge decides whether a found passage states the
same fact as a hand-picked note, and people re-check some of those answers. The tests build invented judged
and candidate tables and small answer sheets, and check how pairs are chosen, how typed answers are read
and applied, how person labels replace judge answers, and how agreement is scored. Output goes only to
temporary folders. No model is called.

Names:
    KEY: the columns that identify one narrator, passage and note pair.
"""
import csv
import importlib.util

import pandas as pd
import pytest

from averagemeout import collection as C

KEY = ["narrator", "start", "end", "sheet_row"]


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
    spec = importlib.util.spec_from_file_location(name, C.ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frames(pairs, answers, runs):
    """Takes:
        pairs: list of (narrator, start, end, sheet_row) tuples.
        answers: judge same_fact answers, one per pair.
        runs: list of (run, sample, pair) tuples saying which run holds which pair.
    Returns:
        A pair of DataFrames: the judged table and the judge candidates table.
    Purpose:
        Builds invented stand-ins for judged.csv and judge_candidates.csv.
    Variables:
        p: one pair tuple.
        a: the judge answer for that pair.
        r: run name.
        s: sample number of the run.
        judged: the judged table.
        cands: the candidates table.
    """
    judged = pd.DataFrame([dict(zip(KEY, p), same_fact=a) for p, a in zip(pairs, answers)])
    cands = pd.DataFrame([dict(run=r, sample=s, **dict(zip(KEY, p))) for r, s, p in runs])
    return judged, cands


def test_fallback_check_takes_every_accepted_pair_adds_decoys_and_hides_the_answers():
    """Checks that the fallback sheet takes every accepted pair, adds rejected decoys, hides judge answers and run names, and is repeatable for a seed."""
    jc = script("judge_collection")
    p = [("N", 10 * i, 10 * i + 5, i) for i in range(8)]
    judged, cands = frames(p, [True, True, True, False, False, False, True, False],
                           [("A", 0, p[0]), ("A", 0, p[3]), ("A", 0, p[4]), ("B", 0, p[1]), ("B", 0, p[5]),
                            ("B", 0, p[2]), ("A", 1, p[6]), ("C", 0, p[7]), ("B", 0, p[0]), ("A", 0, ("M", 0, 5, 9))])
    pairs, accepted, rejected = jc.fallback_pairs(judged, cands, ["A", "B"], {"N"}, 2, {p[2]}, seed=3)
    got = set(pairs.itertuples(index=False, name=None))
    assert list(pairs.columns) == KEY  # no judge answer and no run name for the labelers to see
    assert accepted == 2 and {p[0], p[1]} <= got  # A's and B's accepted first-sample pairs, minus the excluded p[2]
    assert rejected == 2 and len(got - {p[0], p[1]}) == 2 and got <= {p[0], p[1], p[3], p[4], p[5]}
    again, _, _ = jc.fallback_pairs(judged, cands, ["A", "B"], {"N"}, 2, {p[2]}, seed=3)
    assert again.equals(pairs)


def test_answers_typed_into_the_label_cell_are_read(tmp_path):
    """Checks that answers typed into the label cell are read for each item id."""
    rs = script("review_sheets")
    path = tmp_path / "export.csv"
    rows = [["ITEM 1 of 2", "N"], ["→ Same fact? y", ""], ["ID", "1 / 0 / 5"],
            ["ITEM 2 of 2", "N"], ["→ Same fact? y/n", "n"], ["ID", "2 / 5 / 9"]]
    csv.writer(open(path, "w", encoding="utf-8", newline=""), lineterminator="\n").writerows(rows)
    assert rs.answers(path) == {"1 / 0 / 5": {"same_fact": "y"}, "2 / 5 / 9": {"same_fact": "n"}}


def test_person_labels_replace_the_judge_only_for_fully_checked_runs(tmp_path):
    """Checks that person labels replace the judge's answers only for runs whose accepted pairs were all checked."""
    ev = script("evaluate_collection")
    a, b, c, d = ("N", 0, 10, 1), ("N", 20, 30, 2), ("N", 40, 50, 3), ("T", 0, 10, 4)
    judged, cands = frames([a, b, c, d], [True, False, True, True],
                           [("A", 0, a), ("A", 0, b), ("B", 0, a), ("B", 0, c), ("A", 0, d)])
    judged.to_csv(tmp_path / "judged.csv", index=False)
    cands.to_csv(tmp_path / "judge_candidates.csv", index=False)
    pd.DataFrame([dict(zip(KEY, a), same_fact="n"), dict(zip(KEY, b), same_fact="y")]).to_csv(
        tmp_path / "fallback_check_1.csv", index=False)
    pd.DataFrame([dict(zip(KEY, a), same_fact="y")]).to_csv(tmp_path / "fallback_check_1_cards.csv", index=False)
    got = ev.judged(tmp_path, tmp_path, narrators={"N"})
    assert got[("A", 0)] == set()  # fully checked: the person's "no" on a counts; the decoy b's "yes" doesn't
    assert got[("B", 0)] == {a, c}  # not fully checked (c has no label): the judge's answers stand
    assert ev.person_checked(tmp_path, tmp_path, narrators={"N"}) == {("A", 0): (1, 1), ("B", 0): (2, 1)}
    assert ev.person_checked(tmp_path, tmp_path)[("A", 0)] == (2, 1)  # without the split, T's pair counts too
    assert ev.judge_vs_person(tmp_path, tmp_path, narrators={"N"}) == dict(
        accepted_checked=1, accepted_confirmed=0, rejected_checked=1, rejected_but_same_fact=1)


def test_a_second_labeler_gets_a_blank_shuffled_copy_and_answers_go_to_their_own_file(tmp_path, monkeypatch):
    """Checks that a second labeler gets a blank shuffled copy, that answers go to that person's own file, and that the original is untouched."""
    rs = script("review_sheets")
    monkeypatch.setattr(rs, "EXP", tmp_path)
    base = pd.DataFrame([dict(narrator="N", start=str(10 * i), end=str(10 * i + 5), sheet_row=str(i), note_text="x",
                              passage="a [[b]] c", same_fact="y" if i % 2 else "n") for i in range(6)])
    base.to_csv(tmp_path / "judge_check_3.csv", index=False)
    path = rs.second_labeler_file(3, "alan")
    copy = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert path.name == "judge_check_3_alan.csv" and set(copy["same_fact"]) == {""}
    assert sorted(copy["sheet_row"]) == sorted(base["sheet_row"])
    rows = [row for r in copy.itertuples() for row in
            (["ITEM 1 of 6", "N"], ["→ Same fact? y", ""], ["ID", f"{r.sheet_row} / {r.start} / {r.end}"])]
    export = tmp_path / "export.csv"
    csv.writer(open(export, "w", encoding="utf-8", newline=""), lineterminator="\n").writerows(rows)
    rs.apply("judge", export, 3, labeler="alan")
    assert set(pd.read_csv(path, dtype=str)["same_fact"]) == {"y"}
    assert pd.read_csv(tmp_path / "judge_check_3.csv", dtype=str, keep_default_na=False).equals(base)  # untouched


def test_two_people_agreement_and_kappa():
    """Checks that agreement and kappa between two people are computed correctly."""
    jc = script("judge_collection")
    assert jc.kappa([True, True, False, False], [True, False, False, False]) == (0.75, 0.5)


def test_typed_answers_with_the_placeholder_or_a_comment_are_read_and_odd_answers_refused(tmp_path, monkeypatch):
    """Checks that answers with the placeholder or a comment are read and that other answers or a bad labeler stop the run with SystemExit."""
    rs = script("review_sheets")
    monkeypatch.setattr(rs, "EXP", tmp_path)
    path = tmp_path / "export.csv"
    rows = [["→ Same fact? y/n n", ""], ["ID", "1 / 0 / 5"], ["→ Same fact? Y - implied", ""], ["ID", "2 / 5 / 9"],
            ["→ Same fact? maybe", ""], ["ID", "3 / 9 / 12"]]
    csv.writer(open(path, "w", encoding="utf-8", newline=""), lineterminator="\n").writerows(rows)
    got = rs.answers(path)
    assert got["1 / 0 / 5"]["same_fact"] == "n" and got["2 / 5 / 9"]["same_fact"] == "y"
    sheet = pd.DataFrame([dict(narrator="N", start=str(s_), end=str(e), sheet_row=str(r), same_fact="")
                          for r, s_, e in ((1, 0, 5), (2, 5, 9), (3, 9, 12))])
    sheet.to_csv(tmp_path / "fallback_check_1.csv", index=False)
    with pytest.raises(SystemExit, match="aren't y or n"):
        rs.apply("fallback", path, part=1)
    with pytest.raises(SystemExit, match="only for"):
        rs.apply("link", path, labeler="katie")


def test_a_fallback_overlap_copy_is_a_blank_sample_and_its_answers_stay_out_of_scoring(tmp_path, monkeypatch):
    """Checks that an overlap copy is a blank sample and that its answers are not used in scoring."""
    rs, ev = script("review_sheets"), script("evaluate_collection")
    monkeypatch.setattr(rs, "EXP", tmp_path)
    base = pd.DataFrame([dict(narrator="N", start=str(10 * i), end=str(10 * i + 5), sheet_row=str(i), note_text="x",
                              passage="a [[b]] c", same_fact="y") for i in range(80)])
    base.to_csv(tmp_path / "fallback_check_1.csv", index=False)
    path = rs.fallback_overlap_file(1, "alan")
    copy = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert path.name == "fallback_check_1_alan.csv" and len(copy) == 50 and set(copy["same_fact"]) == {""}
    assert set(copy["sheet_row"]) <= set(base["sheet_row"])
    copy.assign(same_fact="n").to_csv(path, index=False)
    labels = ev.person_labels(tmp_path)
    assert len(labels) == 80 and set(labels.values()) == {True}


def card_export(path, sheet, answers):
    """Takes:
        path: file to write the exported card sheet to.
        sheet: table of items, whose rows become cards in that order.
        answers: answer text typed into each card, one per row.
    Returns:
        The path that was written.
    Purpose:
        Writes a card sheet in the format of a downloaded export, with the answers in the answer cells.
    Variables:
        rows: the CSV rows being written.
        i: card number, starting at 1.
        r: one row of the sheet.
        a: the answer for that row.
        row: one CSV row of a card.
    """
    rows = [row for i, (r, a) in enumerate(zip(sheet.itertuples(), answers), start=1)
            for row in ([f"ITEM {i} of {len(sheet)}", r.narrator], ["→ Same fact? y/n", a],
                        ["ID", f"{r.sheet_row} / {r.start} / {r.end}"])]
    csv.writer(open(path, "w", encoding="utf-8", newline=""), lineterminator="\n").writerows(rows)
    return path


def test_an_export_is_applied_only_to_the_file_its_sheet_was_made_from(tmp_path, monkeypatch):
    """Checks that an export is applied only to the file its sheet came from, and that wrong, reordered or duplicated exports stop with SystemExit and change nothing."""
    rs = script("review_sheets")
    monkeypatch.setattr(rs, "EXP", tmp_path)
    full = pd.DataFrame([dict(narrator="N", start=str(10 * i), end=str(10 * i + 5), sheet_row=str(i), note_text="x",
                              passage="a [[b]] c", same_fact="") for i in range(60)])
    full.to_csv(tmp_path / "fallback_check_1.csv", index=False)
    copy_path = rs.fallback_overlap_file(1, "alan")
    copy = pd.read_csv(copy_path, dtype=str, keep_default_na=False)
    before = {p.name: p.read_bytes() for p in tmp_path.glob("fallback_check_1*.csv")}
    with pytest.raises(SystemExit, match="10 of its items aren't in fallback_check_1_alan.csv"):
        rs.apply("fallback", card_export(tmp_path / "full.csv", full, ["y"] * 60), part=1, labeler="alan")
    with pytest.raises(SystemExit, match="10 of fallback_check_1.csv's items aren't in it"):
        rs.apply("fallback", card_export(tmp_path / "copy.csv", copy, ["y"] * 50), part=1)
    with pytest.raises(SystemExit, match="another order"):  # the same pairs, shuffled: e.g. a judge round's two copies
        rs.apply("fallback", card_export(tmp_path / "rev.csv", full[::-1], ["y"] * 60), part=1)
    with pytest.raises(SystemExit, match="more than once"):  # the other copy's cards pasted below this one's
        rs.apply("fallback", card_export(tmp_path / "both.csv", pd.concat([copy, copy[::-1]]), ["y"] * 50 + ["n"] * 50),
                 part=1, labeler="alan")
    assert {p.name: p.read_bytes() for p in tmp_path.glob("fallback_check_1*.csv")} == before
    rs.apply("fallback", card_export(tmp_path / "copy.csv", copy, ["n"] * 50), part=1, labeler="alan")
    assert set(pd.read_csv(copy_path, dtype=str)["same_fact"]) == {"n"}


def test_apply_lists_the_items_left_unanswered(tmp_path, monkeypatch, capsys):
    """Checks that applying an export reports which items were left unanswered."""
    rs = script("review_sheets")
    monkeypatch.setattr(rs, "EXP", tmp_path)
    sheet = pd.DataFrame([dict(narrator="N", start=str(10 * i), end=str(10 * i + 5), sheet_row=str(i), same_fact="")
                          for i in range(5)])
    sheet.to_csv(tmp_path / "fallback_check_1.csv", index=False)
    rs.apply("fallback", card_export(tmp_path / "e.csv", sheet, ["y", "", "n", "y", ""]), part=1)
    assert "2 unanswered: ITEM 2, 5" in capsys.readouterr().out
    rs.apply("fallback", card_export(tmp_path / "e.csv", sheet, ["y"] * 5), part=1)
    assert "unanswered" not in capsys.readouterr().out


def test_the_top_test_run_and_runs_within_5_points_are_flagged_until_all_their_accepted_pairs_are_labeled():
    """Checks that the top test run and runs within 5 points are flagged until all their accepted pairs have person labels."""
    ev = script("evaluate_collection")
    comps = pd.DataFrame(dict(top="P5", run=["P1", "P0", "P2"], within_5_points=[True, False, True]))
    status = {"P5": (115, 115), "P1": (98, 60), "P0": (100, 0), "P2": (0, 0)}
    flags = "\n".join(ev.person_check_flags(status, comps, "test"))
    assert "P1 (within 5 points of P5): 60 of 98" in flags  # P0 isn't within 5 points; P2 has no pairs to check
    assert "P5" not in flags.replace("of P5", "") and "P0" not in flags and "P2" not in flags
    status["P5"] = (115, 112)  # blanks on the sheet: P5 keeps the judge's answers
    assert "P5 (top run): 112 of 115" in "\n".join(ev.person_check_flags(status, comps, "test"))
    assert ev.person_check_flags(status, comps, "dev") == []  # section 8's person check covers the test narrators
    assert ev.person_check_flags({"P5": (115, 115), "P1": (98, 98), "P2": (0, 0)}, comps, "test") == []
    assert "P5 (top run): 0 of 3" in "\n".join(ev.person_check_flags({"P5": (3, 0)}, comps.iloc[:0], "test"))


def test_fallback_runs_on_the_files_judge_run_writes_and_refuses_reworded_notes(tmp_path, monkeypatch):
    """Checks that the fallback command works from the files the judge run writes and stops with SystemExit when a note was reworded after judging."""
    jc = script("judge_collection")
    cfg = jc.load_config("configs/expansion.yaml")
    model = dict(cfg["models"][cfg["judge"]], alias=cfg["judge"])
    gold = pd.DataFrame(dict(narrator="T", sheet_row=[1, 2, 3], note_text=["a", "b", "c"]))
    p = [("T", 10 * i, 10 * i + 5, i) for i in (1, 2, 3)]
    judged, cands = frames(p, [True, False, True], [("A", 0, t) for t in p])
    judged.to_csv(tmp_path / "judged.csv", index=False)
    cands.to_csv(tmp_path / "judge_candidates.csv", index=False)  # as `run` writes it: no note text
    monkeypatch.setattr(C, "passage", lambda n, s, e: "x [[y]] z")
    monkeypatch.setattr(C, "gold", lambda: gold)
    answered = [dict(id=C.judge_request(*t, text, model)["id"], parsed={"same_fact": a})
                for t, text, a in zip(p, "abc", [True, False, True])]
    monkeypatch.setattr(jc.llm, "load_responses", lambda alias: answered)
    monkeypatch.setattr(jc, "JUDGED", tmp_path / "judged.csv")
    monkeypatch.setattr(jc, "CANDIDATES", tmp_path / "judge_candidates.csv")
    monkeypatch.setattr(jc, "fallback_file", lambda part, labeler="": tmp_path / f"fallback_check_{part}.csv")
    monkeypatch.setattr("sys.argv", ["judge_collection.py", "fallback", "--runs", "A"])
    jc.main()
    sheet = pd.read_csv(tmp_path / "fallback_check_1.csv")
    assert sorted(sheet["sheet_row"]) == [1, 2, 3] and sheet["same_fact"].isna().all()
    (tmp_path / "fallback_check_1.csv").unlink()
    gold.loc[gold["sheet_row"] == 2, "note_text"] = "b, reworded"  # the judge answered the old wording only
    with pytest.raises(SystemExit, match="1 candidate pairs .* reworded"):
        jc.main()
    gold.loc[gold["sheet_row"] == 2, "note_text"] = "a"  # note 1's wording: answered, but not judged.csv's answer
    with pytest.raises(SystemExit, match="1 candidate pairs "):
        jc.main()

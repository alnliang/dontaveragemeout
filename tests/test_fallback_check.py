import csv
import importlib.util

import pandas as pd

from averagemeout import collection as C

KEY = ["narrator", "start", "end", "sheet_row"]


def script(name):
    spec = importlib.util.spec_from_file_location(name, C.ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frames(pairs, answers, runs):
    """judged.csv and judge_candidates.csv for pairs (narrator, start, end, sheet_row) and the runs that hold them."""
    judged = pd.DataFrame([dict(zip(KEY, p), same_fact=a) for p, a in zip(pairs, answers)])
    cands = pd.DataFrame([dict(run=r, sample=s, **dict(zip(KEY, p))) for r, s, p in runs])
    return judged, cands


def test_fallback_check_takes_every_accepted_pair_adds_decoys_and_hides_the_answers():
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
    rs = script("review_sheets")
    path = tmp_path / "export.csv"
    rows = [["ITEM 1 of 2", "N"], ["→ Same fact? y", ""], ["ID", "1 / 0 / 5"],
            ["ITEM 2 of 2", "N"], ["→ Same fact? y/n", "n"], ["ID", "2 / 5 / 9"]]
    csv.writer(open(path, "w", encoding="utf-8", newline=""), lineterminator="\n").writerows(rows)
    assert rs.answers(path) == {"1 / 0 / 5": {"same_fact": "y"}, "2 / 5 / 9": {"same_fact": "n"}}


def test_person_labels_replace_the_judge_in_scoring(tmp_path):
    ev = script("evaluate_collection")
    a, b = ("N", 0, 10, 1), ("N", 20, 30, 2)
    judged, cands = frames([a, b], [True, False], [("A", 0, a), ("A", 0, b)])
    judged.to_csv(tmp_path / "judged.csv", index=False)
    cands.to_csv(tmp_path / "judge_candidates.csv", index=False)
    pd.DataFrame([dict(zip(KEY, a), same_fact="n"), dict(zip(KEY, b), same_fact="y")]).to_csv(
        tmp_path / "fallback_check_1.csv", index=False)
    assert ev.judged(tmp_path, tmp_path)[("A", 0)] == {b}  # the person overrules the judge both ways
    assert ev.person_checked(tmp_path, tmp_path)[("A", 0)] == (1, 1)
    assert ev.judge_vs_person(tmp_path, tmp_path) == dict(accepted_checked=1, accepted_confirmed=0,
                                                          rejected_checked=1, rejected_but_same_fact=1)
    (tmp_path / "fallback_check_1.csv").unlink()
    assert ev.judged(tmp_path, tmp_path)[("A", 0)] == {a}  # no labels: the judge's answers stand


def test_a_second_labeler_gets_a_blank_shuffled_copy_and_answers_go_to_their_own_file(tmp_path, monkeypatch):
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
    jc = script("judge_collection")
    assert jc.kappa([True, True, False, False], [True, False, False, False]) == (0.75, 0.5)

import sys

import pandas as pd

from averagemeout import data as D

sys.path.insert(0, str(D.ROOT / "scripts"))
import audit_notes as A  # noqa: E402
import atomize_notes as AT  # noqa: E402

QUOTE = "I became a nurse because when I was 13 years old, I was locked up in a psych ward."
CONTEXT = QUOTE + " Asked about my sister in Chilapas, we talked on Sunday."


def row(note, cluster="Age", strict=True, narrator="A", start=0):
    return dict(narrator=narrator, note=note, note_cluster=cluster, strict_age=strict, start=start)


def test_one_age_note_keeps_the_earliest_strict_number_note_per_narrator():
    df = pd.DataFrame([row("I'm a grandparent.", strict=False, start=1), row("I'm 23", start=2),
                       row("I was born in 1991", start=3), row("I'm 23", narrator="B", start=1),
                       row("I like trains", cluster="Hobbies/Affinities", strict=False, start=4)])
    out, dropped = A.one_age_note(df)
    assert dropped == 2
    assert out[out["note_cluster"] == "Age"].groupby("narrator").size().max() == 1
    assert set(out["note"]) == {"I'm 23", "I like trains"}


def test_a_strict_age_flag_without_a_number_does_not_survive():
    out, dropped = A.one_age_note(pd.DataFrame([row("I'm a grandparent.")]))
    assert out.empty and dropped == 1


def test_split_notes_must_cut_words_from_the_quote():
    ok = AT.exact("I became a nurse", QUOTE, CONTEXT)
    assert ok == ("I became a nurse", None)
    text, why = AT.exact("I became a nurse because I was shy", QUOTE, CONTEXT)
    assert text is None and why


def test_a_fix_may_not_add_words_outside_brackets_or_cut_a_negation():
    quote = "I did not go to school."
    assert AT.exact("[In high school] I did not go to school.", quote, quote + " In high school")[1] is None
    assert AT.exact("I went to school.", quote, quote)[1]
    assert AT.exact("[In high school] I went to school.", quote, quote + " In high school")[1]


def test_decide_drops_a_note_whose_fix_fails_the_check_and_follows_the_model_otherwise():
    r = type("R", (), dict(note="Maybe", note_cluster="Academics"))
    keep, _ = A.decide(r, dict(decision="keep", notes=[]), CONTEXT, QUOTE)
    assert [n["note"] for n in keep] == ["Maybe"]
    gone, _ = A.decide(r, dict(decision="drop", notes=[]), CONTEXT, QUOTE)
    assert gone == []
    bad = dict(decision="fix", notes=[dict(text="I was a nurse", cluster="Career/Work", strict_age=False)])
    out, failed = A.decide(r, bad, CONTEXT, QUOTE)
    assert out == [] and failed
    split = dict(decision="split", notes=[dict(text="I became a nurse", cluster="Career/Work", strict_age=False),
                                          dict(text="when I was 13 years old, I was locked up in a psych ward",
                                               cluster="Gender Discovery", strict_age=False)])
    out, failed = A.decide(r, split, CONTEXT, QUOTE)
    assert len(out) == 2 and not failed


def test_pink_split_has_no_shared_narrators_and_ids_are_stable():
    ex, held = A.pink_split()
    assert not set(ex["narrator"]) & set(held["narrator"]) and len(ex) + len(held) == 95
    notes = pd.DataFrame(dict(narrator=["A", "A", "A"], start=[5, 5, 9], end=[8, 8, 12]))
    assert list(A.with_ids(notes)["nid"]) == ["5-8#0", "5-8#1", "9-12#0"]


def test_a_pink_note_never_survives_unchanged():
    r = type("R", (), dict(note="I became a nurse", note_cluster="Career/Work"))
    out, _ = A.decide(r, dict(decision="keep", notes=[]), CONTEXT, QUOTE, pink=True)
    assert out == []
    same = dict(decision="fix", notes=[dict(text="I became a nurse", cluster="Career/Work", strict_age=False)])
    assert A.decide(r, same, CONTEXT, QUOTE, pink=True)[0] == []
    fix = dict(decision="split", notes=[dict(text="I became a nurse because when I was 13 years old",
                                             cluster="Career/Work", strict_age=False)])
    out, _ = A.decide(r, fix, CONTEXT, QUOTE, pink=True)
    assert [n["note"] for n in out] == ["I became a nurse because when I was 13 years old"]


def test_drop_overlaps_keeps_the_longer_note_of_a_narrator():
    df = pd.DataFrame(dict(narrator=["A", "A", "B", "A"],
                           note=["I dreaded school.", "I dreaded school every day, straight through junior high.",
                                 "I dreaded school.", "I went [to the] school"]))
    out, n = A.drop_overlaps(df)
    assert n == 1 and list(out.index) == [1, 2, 3]


def test_drop_overlaps_compares_bracket_words_and_handles_no_rows():
    df = pd.DataFrame(dict(narrator=["A", "A"], note=["I read it [Mira's zine]", "I read it [Nevada] when it came out."]))
    assert A.drop_overlaps(df)[1] == 0
    df = pd.DataFrame(dict(narrator=["A", "A"], note=["I took the class", "I took the class [at Emerson]"]))
    out, n = A.drop_overlaps(df)
    assert n == 1 and list(out.index) == [1]
    empty = df.iloc[0:0]
    assert list(A.drop_overlaps(empty)[0].columns) == list(df.columns)


def test_human_edits_drop_and_replace_and_tolerate_a_state_already_reached():
    import build_expansion as BE
    notes = pd.DataFrame(dict(narrator=["A", "A", "A"], cluster=["X", "X", "X"],
                              note=["gone", "old [b]", "fine"]))
    ed = pd.DataFrame(dict(narrator=["A", "A", "A"], cluster=["X"] * 3, old_note=["gone", "old [b]", "never"],
                           new_note=["", "old", ""]))
    assert list(BE.apply_human_edits(notes, ed)["note"]) == ["old", "fine"]

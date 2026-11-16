"""This file checks the audit passes of scripts/audit_notes.py for the notes data expansion (silver notes made from interview transcripts).
An audit pass asks a model to keep, drop, fix or split each note, and the script then applies those answers with fixed rules.
The tests feed made-up notes and made-up model answers to the rules and check which notes survive, how clusters are moved or merged, and that tables keep their columns when every row is removed.
The model is never called, and nothing is written to disk.
Names:
    A: the audit_notes script module.
    AT: the atomize_notes script module.
    QUOTE: a sample narrator quote.
    CONTEXT: the quote followed by extra conversation text.
    MODEL: the settings of the opus model from configs/expansion.yaml, with an alias.
"""

import sys

import pandas as pd

from averagemeout import data as D

sys.path.insert(0, str(D.ROOT / "scripts"))
import audit_notes as A  # noqa: E402
import atomize_notes as AT  # noqa: E402

QUOTE = "I became a nurse because when I was 13 years old, I was locked up in a psych ward."
CONTEXT = QUOTE + " Asked about my sister in Chilapas, we talked on Sunday."


def row(note, cluster="Age", strict=True, narrator="A", start=0):
    """Takes:
        note: the note text.
        cluster: the note cluster, Age by default.
        strict: whether the note is flagged as a strict age note.
        narrator: the narrator name.
        start: position of the quote in the transcript.
    Returns:
        A dict that is one row of the notes table.
    Purpose:
        Builds one made-up note row for the age tests.
    """
    return dict(narrator=narrator, note=note, note_cluster=cluster, strict_age=strict, start=start)


def test_one_age_note_keeps_the_earliest_strict_number_note_per_narrator():
    """Checks that only the earliest strict age note that holds a number is kept for each narrator, and other clusters are untouched."""
    df = pd.DataFrame([row("I'm a grandparent.", strict=False, start=1), row("I'm 23", start=2),
                       row("I was born in 1991", start=3), row("I'm 23", narrator="B", start=1),
                       row("I like trains", cluster="Hobbies/Affinities", strict=False, start=4)])
    out, dropped = A.one_age_note(df)
    assert dropped == 2
    assert out[out["note_cluster"] == "Age"].groupby("narrator").size().max() == 1
    assert set(out["note"]) == {"I'm 23", "I like trains"}


def test_a_strict_age_flag_without_a_number_does_not_survive():
    """Checks that a note flagged as an age note but with no number is dropped."""
    out, dropped = A.one_age_note(pd.DataFrame([row("I'm a grandparent.")]))
    assert out.empty and dropped == 1


def test_split_notes_must_cut_words_from_the_quote():
    """Checks that a split note must be made of words cut from the quote, and a note with added words is refused."""
    ok = AT.exact("I became a nurse", QUOTE, CONTEXT)
    assert ok == ("I became a nurse", None)
    text, why = AT.exact("I became a nurse because I was shy", QUOTE, CONTEXT)
    assert text is None and why


def test_a_fix_may_not_add_words_outside_brackets_or_cut_a_negation():
    """Checks that a fix may add words only inside brackets taken from the context, and may not cut a negation."""
    quote = "I did not go to school."
    assert AT.exact("[In high school] I did not go to school.", quote, quote + " In high school")[1] is None
    assert AT.exact("I went to school.", quote, quote)[1]
    assert AT.exact("[In high school] I went to school.", quote, quote + " In high school")[1]


def test_decide_drops_a_note_whose_fix_fails_the_check_and_follows_the_model_otherwise():
    """Checks that a note is dropped when its fix fails the check, and that keep, drop and split answers from the model are followed otherwise."""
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
    """Checks that the two pink groups share no narrators, and that note ids are numbered in a stable order."""
    ex, held = A.pink_split()
    assert not set(ex["narrator"]) & set(held["narrator"]) and len(ex) + len(held) == 95
    notes = pd.DataFrame(dict(narrator=["A", "A", "A"], start=[5, 5, 9], end=[8, 8, 12]))
    assert list(A.with_ids(notes)["nid"]) == ["5-8#0", "5-8#1", "9-12#0"]


def test_a_pink_note_never_survives_unchanged():
    """Checks that a pink note is dropped when the model keeps it or fixes it to the same text, and survives only when changed."""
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
    """Checks that when one note of a narrator holds another, the longer one is kept, and notes of other narrators are not compared."""
    df = pd.DataFrame(dict(narrator=["A", "A", "B", "A"],
                           note=["I dreaded school.", "I dreaded school every day, straight through junior high.",
                                 "I dreaded school.", "I went [to the] school"]))
    out, n = A.drop_overlaps(df)
    assert n == 1 and list(out.index) == [1, 2, 3]


def test_drop_overlaps_compares_bracket_words_and_handles_no_rows():
    """Checks that overlap removal compares bracket words, and that an empty table keeps its columns."""
    df = pd.DataFrame(dict(narrator=["A", "A"], note=["I read it [Mira's zine]", "I read it [Nevada] when it came out."]))
    assert A.drop_overlaps(df)[1] == 0
    df = pd.DataFrame(dict(narrator=["A", "A"], note=["I took the class", "I took the class [at Emerson]"]))
    out, n = A.drop_overlaps(df)
    assert n == 1 and list(out.index) == [1]
    empty = df.iloc[0:0]
    assert list(A.drop_overlaps(empty)[0].columns) == list(df.columns)


def test_human_edits_drop_and_replace_and_tolerate_a_state_already_reached():
    """Checks that human edits drop and replace notes, and that an edit already applied or not matching any note is ignored."""
    import build_expansion as BE
    notes = pd.DataFrame(dict(narrator=["A", "A", "A"], cluster=["X", "X", "X"],
                              note=["gone", "old [b]", "fine"]))
    ed = pd.DataFrame(dict(narrator=["A", "A", "A"], cluster=["X"] * 3, old_note=["gone", "old [b]", "never"],
                           new_note=["", "old", ""]))
    assert list(BE.apply_human_edits(notes, ed)["note"]) == ["old", "fine"]


def test_first_person_floor():
    """Checks that the first-person pattern rejects notes with no first-person words and accepts notes that have them."""
    for bad in ("being super unmotivated by online school", "barely being able to finish the semester [online]",
                "an oral history class that took Spring of the first year", "it [Gálvez] was a very small city",
                "My pronouns are she/hers.".replace("My", "The")):
        assert not A.FIRST_PERSON.search(bad), bad
    for good in ("we moved to Comitán de Domínguez.", "[I was] super unmotivated by online school",
                 "an oral history class I took", "My name is Bernie"):
        assert A.FIRST_PERSON.search(good), good


def test_bracket_limit_is_four_words_unless_raised():
    """Checks that a bracket may hold at most four words unless a higher limit is passed."""
    quote = "But I'm deciding to go back to school because of my scholarships"
    note = "[I'm going back to school now] because of my scholarships"
    assert "four words" in AT.exact(note, quote, quote + " going now")[1]
    assert AT.exact(note, quote, quote + " going now", 6)[1] is None


MODEL = dict(__import__("averagemeout.data", fromlist=["x"]).load_config("configs/expansion.yaml")["models"]["opus"], alias="opus")


def _third_notes():
    """Takes:
        Nothing.
    Returns:
        A one-row table with one made-up note.
    Purpose:
        Gives a small notes table for the pass 3 tests.
    """
    return pd.DataFrame([dict(narrator="Aoife", start=0, end=20, note="It was a small town.", note_cluster="Hometown",
                              quote="It was a small town.", nid="0-20#0")])


def test_pass3_floor_that_removes_every_note_keeps_the_columns():
    """Checks that when pass 3 removes every note the result is empty but keeps its columns and counts the drop."""
    r = [dict(id=A.request("Aoife", _third_notes(), MODEL, False, False, True)["id"],
              parsed=dict(audit=[dict(id="0-20#0", decision="keep", category="none", reason="", notes=[])]))]
    out, _, counts = A.build(_third_notes(), r, False, False, True)
    assert out.empty and "narrator" in out.columns and counts["floor_dropped"] == 1


def test_pass3_does_not_publish_a_narrator_without_an_answer():
    """Checks that a narrator with no model answer is counted as unanswered and its notes are not published."""
    out, _, counts = A.build(_third_notes(), [], False, False, True)
    assert counts["unanswered"] == 1 and counts["skipped_ok"] == 0


def test_list_screen_flags_lists_and_character_notes_include_all_personality_notes():
    """Checks that the character notes are the personality notes only, and that the list screen flags a list but not a plain sentence."""
    notes = pd.DataFrame(dict(narrator=["N"] * 4, note=["I'm anti-state, anti-borders, anti-police.", "I'm shy.",
                                                        "I like tea.", "I'm Jewish, white, and queer."],
                              note_cluster=["Personality/Characteristics", "Personality/Characteristics", "Hobbies/Affinities",
                                            "Religion"]))
    got = A.character_notes(notes)
    assert list(got["note"]) == ["I'm anti-state, anti-borders, anti-police.", "I'm shy."]  # identity clusters are not read
    assert A.LIST_SCREEN.search("I collaborate with A, B, and C")
    assert not A.LIST_SCREEN.search("I like tea.")


def test_list_screen_flags_a_two_item_list():
    """Checks that the two-name pattern flags a two-item list of names and not an ordinary sentence with and."""
    import audit_notes as AU
    assert AU.TWO_NAMES.search("[We'd go to] mostly Majestic and The Basement in Northampton") and not AU.TWO_NAMES.search('Craig and I moved to Los Angeles.')


def _n(nid, note, cluster, narrator="N", start=0):
    """Takes:
        nid: note id.
        note: the note text.
        cluster: the note cluster.
        narrator: the narrator name.
        start: position of the note in the transcript.
    Returns:
        A dict that is one row of the notes table.
    Purpose:
        Builds one made-up note row for the pass 6, 7 and 8 tests.
    """
    return dict(narrator=narrator, nid=nid, note=note, note_cluster=cluster, start=start, end=start + 1, quote=note)


def _answer(monkeypatch, name, parsed):
    """Takes:
        monkeypatch: the pytest tool used to replace a function for one test.
        name: name of the request function to replace in the script.
        parsed: the made-up model answer.
    Returns:
        A list with one answer record that holds parsed.
    Purpose:
        Replaces the request builder so it returns a fixed id, and returns the matching answer record.
    Variables:
        a: extra positional arguments ignored by the fake request builder.
    """
    monkeypatch.setattr(A, name, lambda narrator, notes, model, *a: {"id": "r"})
    return [dict(id="r", parsed=parsed)]


def test_pass6_build_with_every_note_dropped_keeps_the_columns(monkeypatch):
    """Checks that pass 6 with every note dropped gives an empty table that keeps its columns."""
    notes = pd.DataFrame([_n("0-1#0", "I'm anti-state, anti-borders.", "Personality/Characteristics")])
    r = _answer(monkeypatch, "character_request", dict(audit=[dict(id="0-1#0", decision="drop", category="none", reason="x", cluster="", notes=[])]))
    out, _, _ = A.build_character(notes, r)
    assert out.empty and "narrator" in out.columns


def test_pass7_moves_caps_and_invalid_targets(monkeypatch):
    """Checks that pass 7 drops a third note in a capped cluster, drops a note whose narrator already has one in the target, keeps a note in place when the move target is invalid, and honours drops."""
    notes = pd.DataFrame([_n("0-1#0", "I grew up in Ohio.", "Hometown", start=0), _n("1-2#0", "I was born in Ohio.", "Hometown", start=1),
                          _n("2-3#0", "I live in Ohio now.", "Hometown", start=2), _n("3-4#0", "I'm just gay.", "Identity Self-Description", start=3),
                          _n("4-5#0", "I'm queer.", "Identity Self-Description", start=4), _n("5-6#0", "I mowed the lawn.", "Hobbies/Affinities", start=5),
                          _n("6-7#0", "I like tea.", "Hobbies/Affinities", start=6), _n("7-8#0", "I'm a lesbian.", "Sexual Orientation", start=7)])

    def a(i, d, c="", why="x"):
        """Takes:
            i: note id.
            d: decision, such as keep, move or drop.
            c: target cluster for a move.
            why: reason text.
        Returns:
            A dict that is one audit answer.
        Purpose:
            Builds one made-up audit answer.
        """
        return dict(id=i, decision=d, cluster=c, reason=why)
    r = _answer(monkeypatch, "cluster_request", dict(audit=[a("0-1#0", "keep"), a("1-2#0", "keep"), a("2-3#0", "keep"),
                                                            a("3-4#0", "move", "Sexual Orientation"), a("4-5#0", "move", "Hobbies/Affinities"),
                                                            a("5-6#0", "drop"), a("6-7#0", "keep")]))
    out, dec, _ = A.build_clusters(notes, r)
    got = dict(zip(out["note"], out["note_cluster"]))
    assert "I live in Ohio now." not in got  # a third Hometown note is dropped
    assert "I'm just gay." not in got  # the narrator already has a Sexual Orientation note
    assert got["I'm queer."] == "Identity Self-Description"  # a move into Hobbies is invalid: kept where it was
    assert "I mowed the lawn." not in got and got["I like tea."] == "Hobbies/Affinities"


def test_pass8_applies_only_valid_same_cluster_groups(monkeypatch):
    """Checks that pass 8 merges a duplicate group only when its notes are in the same cluster, and ignores groups that span clusters."""
    notes = pd.DataFrame([_n("0-1#0", "I dressed up on weekends.", "Hobbies/Affinities"), _n("1-2#0", "[I dressed up on weekends] in the 60s.", "Hobbies/Affinities", start=1),
                          _n("2-3#0", "I like tea.", "Hobbies/Affinities", start=2), _n("3-4#0", "I am from Ohio.", "Hometown", start=3)])
    r = _answer(monkeypatch, "dedupe_request", dict(groups=[dict(keep="0-1#0", drop=["1-2#0"], reason="same fact"),
                                                           dict(keep="2-3#0", drop=["3-4#0"], reason="different clusters")]))
    out, dec, counts = A.build_dedupe(notes, r)
    assert set(out["note"]) == {"I dressed up on weekends.", "I like tea.", "I am from Ohio."}
    assert counts["dropped"] == 1 and counts["groups_ignored"] == 1


def test_pass8_does_not_drop_another_narrators_note_with_the_same_id(monkeypatch):
    """Checks that pass 8 never drops a note of another narrator that happens to have the same note id."""
    notes = pd.DataFrame([_n("0-1#0", "I like tea.", "Hobbies/Affinities", narrator="A"), _n("1-2#0", "I drink tea.", "Hobbies/Affinities", narrator="A", start=1),
                          _n("1-2#0", "I like jazz.", "Hobbies/Affinities", narrator="B", start=1)])
    monkeypatch.setattr(A, "dedupe_request", lambda narrator, notes, model: {"id": narrator})
    r = [dict(id="A", parsed=dict(groups=[dict(keep="0-1#0", drop=["1-2#0"], reason="same")])), dict(id="B", parsed=dict(groups=[]))]
    out, _, counts = A.build_dedupe(notes, r)
    assert set(out["note"]) == {"I like tea.", "I like jazz."} and counts["dropped"] == 1

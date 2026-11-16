"""Checks how silver notes are picked, gated, merged and written in the notes data expansion.

This file belongs to the notes data expansion (silver notes from transcripts). It uses one invented
interview text and fake model answers to check that only the narrator's own words, quoted exactly,
are kept, that runs are merged without losing or repeating passages, and that silver notes are
re-checked and never written under data/raw. It reads the real manifest and sheet header once and
writes only to temporary folders. No model is called.

Names:
    TEXT: the invented interview text with an interviewer, another speaker and the narrator.
    NARRATOR: (start, end) of the narrator's turn inside TEXT.
    QUOTES: quotes a fake model returns, some exact, some not.
"""
import importlib.util

import pandas as pd
import pytest

from averagemeout import collection as C
from averagemeout import transcripts as T

# Interviewer, then another speaker, then the narrator, whose turn repeats the other speaker's words and holds a page
# header and a curly apostrophe.
TEXT = ("Rodriguez: Your pronouns?\n\nPritykin: They, them.\n\nBurrus: I’m Alex. Once I said they, them. too, "
        "but not now. NYC TOHP Transcript #230: Burris - Page 2 (of 17) the rest of my answer.\n")
NARRATOR = (TEXT.index("I’m Alex."), len(TEXT) - 1)
QUOTES = ["They, them.", "Your pronouns?", "I'm Alex.", "not now. NYC TOHP Transcript #230: Burris", "He, him."]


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


@pytest.fixture
def interview(monkeypatch):
    """Takes:
        monkeypatch: pytest tool used to replace the transcript and narrator turn lookups.
    Returns:
        A pair: a list with one fake model request and a list with its fake response.
    Purpose:
        Makes the collection module read the invented interview and gives a fake model answer with the QUOTES.
    Variables:
        reqs: the fake request list.
        responses: the fake response list.
        q: one quote from QUOTES.
    """
    monkeypatch.setattr(C, "transcript", lambda narrator: (TEXT, *T.fold_with_map(TEXT)))
    monkeypatch.setattr(C, "narrator_turns", lambda narrator: (NARRATOR,))
    reqs = [dict(id="r1", pipeline="P0", narrator="N", group="all", sample=0, model={"alias": "opus"})]
    responses = [dict(id="r1", parsed={"details": [dict(quote=q, cluster="Pronouns") for q in QUOTES]})]
    return reqs, responses


def test_the_narrator_turn_gate_keeps_only_the_narrators_own_words_quoted_exactly(interview):
    """Checks that the narrator turn gate keeps only the narrator's own words quoted exactly and drops other speakers and inexact quotes."""
    kept, dropped = C.picks(*interview, narrator_only=True)
    assert set(kept["quote"]) == {"they, them.", "I’m Alex."}  # the narrator's later "they, them.", not Pritykin's
    assert all(TEXT[s:e] == q for s, e, q in zip(kept["start"], kept["end"], kept["quote"]))
    assert (dropped["start"] >= 0).sum() == 2 and (dropped["start"] == -1).sum() == 1  # gated vs. not verbatim
    off, _ = C.picks(*interview)  # without the gate nothing changes: first occurrence, the model's own string
    assert set(off["quote"]) == set(QUOTES[:4]) and off.loc[off["quote"] == "They, them.", "start"].item() == \
        TEXT.index("They, them.")


def test_another_speakers_label_inside_a_narrator_turn_cuts_it(tmp_path, monkeypatch):
    """Checks that another speaker's label inside a narrator turn cuts the turn so that speaker's words are left out."""
    text = ("Jones-Williams: Go on.\n\nMolinari: He jumped off the Verrazano- Jones-Williams: Oh my god. Molinari: "
            "Several years before.\n")
    (tmp_path / "turns").mkdir()
    a, b = text.index("He jumped"), text.index("before.") + len("before.")
    pd.DataFrame(dict(label=["Jones-Williams", "Molinari"], role=["interviewer", "narrator"],
                      start=[text.index("Go on."), a], end=[text.index("Go on.") + 6, b])).to_csv(
        tmp_path / "turns" / f"{T.slug('Callan Molinari')}.csv", index=False)
    monkeypatch.setattr(C, "TDIR", tmp_path)
    monkeypatch.setattr(C, "transcript", lambda narrator: (text, *T.fold_with_map(text)))
    C.narrator_turns.cache_clear()
    try:
        spans = [text[s:e] for s, e in C.narrator_turns("Callan Molinari")]
    finally:
        C.narrator_turns.cache_clear()
    assert spans == ["He jumped off the Verrazano- ", "Several years before."]  # not the interviewer's "Oh my god."


def test_candidates_are_the_manifests_plain_candidates():
    """Checks that the candidates group matches the manifest and that a non-expansion narrator stops the build with SystemExit."""
    names = C.narrators(["candidates"])
    assert len(names) == 31 and "Dean Spade" in names
    assert not {"Emmy Pritykin", "Chelsea Goodwin", "Barms", "Christy Road Carrera"} & set(names)
    be = script("build_expansion")
    be.check_narrators(pd.DataFrame(dict(narrator=names)))
    with pytest.raises(SystemExit, match="not expansion narrators"):
        be.check_narrators(pd.DataFrame(dict(narrator=names + ["Alexandra Burrus"])))


def test_run_collection_writes_gated_picks_to_out_for_model_and_voted_pipelines(interview, tmp_path, monkeypatch):
    """Checks that the collection script writes gated picks to the chosen folder for model pipelines and for the voted P5 pipeline."""
    rc = script("run_collection")
    reqs, responses = interview
    monkeypatch.setattr(rc, "build", lambda *args: reqs)
    monkeypatch.setattr(rc.llm, "load_responses", lambda alias: responses)
    argv = ["run_collection.py", "picks", "--pipeline", "P0", "--model", "opus", "--narrators", "N",
            "--narrator-turns-only", "--out", str(tmp_path / "picks")]
    monkeypatch.setattr("sys.argv", argv)
    rc.main()
    assert set(pd.read_csv(tmp_path / "picks" / "P0_opus.csv")["quote"]) == {"they, them.", "I’m Alex."}
    pritykin = TEXT.index("They, them.")
    for run in ("P2", "P3_opus", "P4-selector_opus"):  # P5's inputs; P4 can add another speaker's sentence
        pd.DataFrame(dict(narrator="N", start=[NARRATOR[0], pritykin], end=[NARRATOR[0] + 9, pritykin + 11],
                          quote=["I’m Alex.", "They, them."], cluster="Pronouns", score=1.0)).to_csv(
            tmp_path / "picks" / f"{run}.csv", index=False)
    monkeypatch.setattr("sys.argv", argv[:3] + ["P5"] + argv[6:])
    rc.main()
    assert pd.read_csv(tmp_path / "picks" / "P5.csv")["quote"].tolist() == ["I’m Alex."]


def test_silver_notes_are_rechecked_and_never_written_under_data_raw(interview, tmp_path, monkeypatch):
    """Checks that silver notes are re-checked against the transcript, record who found them, and are refused under data/raw."""
    be = script("build_expansion")
    monkeypatch.setattr(be, "turns", lambda narrator: pd.DataFrame(
        dict(label=["Burrus"], role=["narrator"], start=[NARRATOR[0]], end=[NARRATOR[1]])))
    monkeypatch.setattr(be, "read_csv_exact", lambda path: pd.DataFrame(dict(narrator=["N"], url=["u"], pdf_sha256=["h"])))
    start = TEXT.index("I’m Alex.")
    picks = pd.DataFrame([dict(narrator="N", cluster="Pronouns", quote="I’m Alex.", start=str(start),
                               end=str(start + 9), pipeline="P0", model="opus", sample="0", request="r1", score="1.0")])
    notes = be.silver(picks)
    assert notes.loc[0, "turn_label"] == "Burrus" and notes.loc[0, "transcript_url"] == "u"
    with pytest.raises(ValueError, match="not an exact"):
        be.silver(picks.assign(quote="I'm Alex."))  # the model's spelling, not the transcript's
    voted = picks.drop(columns=["model", "request"]).assign(pipeline="P5", models="P2,P3_opus")  # P5's columns
    assert be.silver(voted).loc[0, ["found_by", "request_id"]].tolist() == ["P2,P3_opus", ""]
    assert be.silver(picks).loc[0, ["found_by", "request_id"]].tolist() == ["opus", "r1"]
    with pytest.raises(SystemExit, match="data/raw"):
        be.write(notes, C.ROOT / "data" / "raw" / "silver_notes.csv")
    be.write(notes, tmp_path / "silver_notes.csv")
    assert len(pd.read_csv(tmp_path / "silver_notes.csv")) == 1


def test_the_gate_for_spans_keeps_only_narrator_speech_quoted_exactly(interview):
    """Checks that the span gate keeps only narrator speech quoted exactly and still returns a full table when nothing is left."""
    start = TEXT.index("I’m Alex.")
    spans = pd.DataFrame(dict(narrator="N", start=[start, TEXT.index("They, them."), TEXT.index("not now.")],
                              end=[start + 9, TEXT.index("They, them.") + 11, TEXT.index("Burris") + 6],
                              quote=["I'm Alex.", "They, them.", "x"]))
    kept, dropped = C.gate(spans)
    assert kept["quote"].tolist() == ["I’m Alex."] and len(dropped) == 2  # another speaker; a page header
    none, _ = C.gate(spans.iloc[:0])
    assert list(none.columns) == list(spans.columns)  # no picks: still a table with every column


def test_the_merge_takes_spans_from_one_run_and_clusters_from_the_other_and_ranks_shared_spans_first():
    """Checks that the merge takes spans from one run and clusters from the other and ranks spans found by both runs first."""
    p0 = pd.DataFrame(dict(narrator="N", start=[10, 100], end=[30, 120], quote=["a short", "only p0"],
                           cluster=["Age", "Race"], score=[1.0, 0.5], request=["r1", "r2"]))
    p5 = pd.DataFrame(dict(narrator="N", start=[8, 200], end=[40, 220], quote=["a longer one", "only p5"],
                           cluster=["Hometown", "Religion"], score=[0.33, 1.0]))
    m = C.merge({"P0_opus": p0, "P5": p5}, span_from="P5", cluster_from="P0_opus")
    first = m.iloc[0]
    assert (first["start"], first["quote"], first["cluster"], first["request"], first["found_by"]) == \
        (8, "a longer one", "Age", "r1", "P0_opus,P5")  # P5's span, P0's cluster and request
    assert first["score"] > m["score"].iloc[1:].max() and len(m) == 3  # shared spans rank first; nothing lost
    assert set(m.loc[m["found_by"] == "P5", "request"]) == {""}


def test_the_merge_keeps_every_distinct_passage_and_never_repeats_one():
    """Checks that the merge keeps every distinct passage, loses none and repeats none when one long quote covers several short ones."""
    # One long P0 quote covers two separate P5 quotes (Abigail Thomas's case): both P5 quotes stay, with P0's cluster.
    p0 = pd.DataFrame(dict(narrator="N", start=[1091, 5000], end=[1260, 5100], quote=["long", "inside"],
                           cluster=["Identity Self-Description", "Age"], score=[1.0, 0.9], request=["r1", "r2"]))
    p5 = pd.DataFrame(dict(narrator="N", start=[1091, 1178, 4990], end=[1156, 1259, 5150],
                           quote=["first", "second", "around"], cluster=["Pronouns", "Pronouns", "Hometown"],
                           score=[1.0, 0.67, 0.33]))
    m = C.merge({"P0_opus": p0, "P5": p5}, span_from="P5", cluster_from="P0_opus")
    assert sorted(m["quote"]) == ["around", "first", "second"]  # P0's two quotes are covered; no P5 quote is lost
    assert set(m.loc[m["quote"].isin(["first", "second"]), "cluster"]) == {"Identity Self-Description"}
    assert m.loc[m["quote"] == "around", ["cluster", "found_by"]].values.tolist() == [["Age", "P0_opus,P5"]]
    assert not any(C.same_span((a.start, a.end), (b.start, b.end))
                   for i, a in enumerate(m.itertuples()) for b in list(m.itertuples())[i + 1:])


def test_rule_6_3_ties_count_overlapping_intervals_among_runs_that_pass_kappa():
    """Checks that rule 6.3 counts ties by overlapping intervals among runs that pass the kappa threshold only."""
    dp = script("decide_pipeline")
    summary = pd.DataFrame(dict(run=list("ABCDE"), cluster_kappa=[0.7, 0.7, 0.7, 0.7, 0.5], semantic_recall_cap3=[
        "0.800 [0.750, 0.850]", "0.760 [0.700, 0.800]", "0.700 [0.600, 0.760]", "0.600 [0.500, 0.700]",
        "0.900 [0.850, 0.950]"]))
    assert dp.ties(summary) == ("A", ["A", "B", "C"], ["A", "B"])  # E has the best recall but fails kappa
    exact = pd.DataFrame(dict(run=["A", "B"], cluster_kappa=[0.7, 0.7],
                              semantic_recall_cap3=["0.850 [0.820, 0.880]", "0.800 [0.700, 0.810]"]))
    assert dp.ties(exact) == ("A", ["A"], ["A"])  # exactly 5 points apart with disjoint intervals: no tie


def test_the_layout_matches_the_hand_picked_notes_with_labels_from_the_teams_narrator_doc(tmp_path, monkeypatch):
    """Checks that the silver sheet layout matches the hand-picked notes with labels from the narrator document and that an unmapped label stops with SystemExit."""
    from averagemeout.data import read_csv_exact
    be = script("build_expansion")
    assert be.STANDARD == list(read_csv_exact(C.ROOT / "data" / "raw" / "sheet1.csv").columns)
    manifest = pd.DataFrame(dict(narrator=["N", "M", "X"], doc_group=["trans men", "nonbinary", "trans women"],
                                 doc_note=["", "Trans Non-binary", ""]))
    monkeypatch.setattr(be, "read_csv_exact", lambda path: manifest)
    notes = pd.DataFrame(dict(narrator=["N", "M", "N"], cluster=["Hometown", "Academics", "Academics"],
                              quote=["I grew up in Ohio", "I studied art", "I'm a major"], start=["50", "10", "5"]))
    be.write_standard(notes, tmp_path)
    sheet = pd.read_csv(tmp_path / "silver_sheet1.csv", keep_default_na=False)
    assert list(sheet.columns) == be.STANDARD
    assert sheet["note_text"].tolist() == ['"I studied art"', '"I\'m a major"', '"I grew up in Ohio"']  # by cluster, narrator
    assert sheet["identity_labels"].tolist() == ["trans non-binary", "trans man", "trans man"]  # the doc's note, else group
    assert len(pd.read_csv(tmp_path / "silver_experimental_details.csv")) == 2  # Academics
    assert len(pd.read_csv(tmp_path / "silver_background_comparisons.csv")) == 1  # Hometown
    manifest.loc[0, "doc_note"] = "an unmapped note"
    with pytest.raises(SystemExit, match="no label mapping"):
        be.standard(notes)


def test_unusable_notes_are_dropped_but_inserted_i_brackets_stay(tmp_path, monkeypatch):
    """Checks that listed and unusable notes are dropped while notes with an inserted [I] are kept."""
    be = script("build_expansion")
    listed = tmp_path / "excluded.csv"
    listed.write_text("narrator,start,end,note,reason\nA,1,5,\"Yeah, pretty young.\",x\n", encoding="utf-8")
    monkeypatch.setattr(be, "EXCLUDED", listed)
    notes = pd.DataFrame({"narrator": ["A", "A", "A", "B"], "start": [1, 9, 20, 1], "end": [5, 12, 30, 5],
                          "note": ["Yeah, pretty young.", "I [inaudible] to Queens", "[I] had short hair", "Yeah, pretty young."]})
    kept = be.drop_unusable(notes)
    assert kept["note"].tolist() == ["[I] had short hair", "Yeah, pretty young."] and kept["narrator"].tolist() == ["A", "B"]

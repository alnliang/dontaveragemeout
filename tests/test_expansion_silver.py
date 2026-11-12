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
    spec = importlib.util.spec_from_file_location(name, C.ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def interview(monkeypatch):
    monkeypatch.setattr(C, "transcript", lambda narrator: (TEXT, *T.fold_with_map(TEXT)))
    monkeypatch.setattr(C, "narrator_turns", lambda narrator: (NARRATOR,))
    reqs = [dict(id="r1", pipeline="P0", narrator="N", group="all", sample=0, model={"alias": "opus"})]
    responses = [dict(id="r1", parsed={"details": [dict(quote=q, cluster="Pronouns") for q in QUOTES]})]
    return reqs, responses


def test_the_narrator_turn_gate_keeps_only_the_narrators_own_words_quoted_exactly(interview):
    kept, dropped = C.picks(*interview, narrator_only=True)
    assert set(kept["quote"]) == {"they, them.", "I’m Alex."}  # the narrator's later "they, them.", not Pritykin's
    assert all(TEXT[s:e] == q for s, e, q in zip(kept["start"], kept["end"], kept["quote"]))
    assert (dropped["start"] >= 0).sum() == 2 and (dropped["start"] == -1).sum() == 1  # gated vs. not verbatim
    off, _ = C.picks(*interview)  # without the gate nothing changes: first occurrence, the model's own string
    assert set(off["quote"]) == set(QUOTES[:4]) and off.loc[off["quote"] == "They, them.", "start"].item() == \
        TEXT.index("They, them.")


def test_another_speakers_label_inside_a_narrator_turn_cuts_it(tmp_path, monkeypatch):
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
    names = C.narrators(["candidates"])
    assert len(names) == 31 and "Dean Spade" in names
    assert not {"Emmy Pritykin", "Chelsea Goodwin", "Barms", "Christy Road Carrera"} & set(names)
    be = script("build_expansion")
    be.check_narrators(pd.DataFrame(dict(narrator=names)))
    with pytest.raises(SystemExit, match="not expansion narrators"):
        be.check_narrators(pd.DataFrame(dict(narrator=names + ["Alexandra Burrus"])))


def test_run_collection_writes_gated_picks_to_out_and_refuses_the_gate_for_voted_pipelines(interview, tmp_path,
                                                                                           monkeypatch):
    rc = script("run_collection")
    reqs, responses = interview
    monkeypatch.setattr(rc, "build", lambda *args: reqs)
    monkeypatch.setattr(rc.llm, "load_responses", lambda alias: responses)
    argv = ["run_collection.py", "picks", "--pipeline", "P0", "--model", "opus", "--narrators", "N",
            "--narrator-turns-only", "--out", str(tmp_path / "picks")]
    monkeypatch.setattr("sys.argv", argv)
    rc.main()
    assert set(pd.read_csv(tmp_path / "picks" / "P0_opus.csv")["quote"]) == {"they, them.", "I’m Alex."}
    monkeypatch.setattr("sys.argv", argv[:3] + ["P5"] + argv[4:])
    with pytest.raises(SystemExit, match="P0 and P1"):
        rc.main()


def test_silver_notes_are_rechecked_and_never_written_under_data_raw(interview, tmp_path, monkeypatch):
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
    with pytest.raises(SystemExit, match="data/raw"):
        be.write(notes, C.ROOT / "data" / "raw" / "silver_notes.csv")
    be.write(notes, tmp_path / "silver_notes.csv")
    assert len(pd.read_csv(tmp_path / "silver_notes.csv")) == 1


def test_rule_6_3_ties_count_overlapping_intervals_among_runs_that_pass_kappa():
    dp = script("decide_pipeline")
    summary = pd.DataFrame(dict(run=list("ABCDE"), cluster_kappa=[0.7, 0.7, 0.7, 0.7, 0.5], semantic_recall_cap3=[
        "0.800 [0.750, 0.850]", "0.760 [0.700, 0.800]", "0.700 [0.600, 0.760]", "0.600 [0.500, 0.700]",
        "0.900 [0.850, 0.950]"]))
    assert dp.ties(summary) == ("A", ["A", "B", "C"], ["A", "B"])  # E has the best recall but fails kappa
    exact = pd.DataFrame(dict(run=["A", "B"], cluster_kappa=[0.7, 0.7],
                              semantic_recall_cap3=["0.850 [0.820, 0.880]", "0.800 [0.700, 0.810]"]))
    assert dp.ties(exact) == ("A", ["A"], ["A"])  # exactly 5 points apart with disjoint intervals: no tie

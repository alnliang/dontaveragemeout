"""This file checks the collection code of the notes data expansion (silver notes made from interview transcripts) and its scoring.
The code builds the model requests that find candidate notes, checks that no request leaks a narrator's own hand-picked notes, keeps only quotes found word for word, votes across models, and scores the picks against the hand-picked notes.
The tests use the local transcripts and gold data, a mock model, and small made-up tables, plus the vLLM and review-sheet scripts.
Inputs are the files under data/transcripts and data/expansion, and temporary folders hold any written files.
Names:
    MODEL: settings of a mock model.
    NARRATOR: one narrator used by several tests.
"""

import shutil

import numpy as np
import pandas as pd
import pytest

from averagemeout import collection as C
from averagemeout import collection_eval as E
from averagemeout.data import file_sha256, load_notes

MODEL = dict(alias="mock", provider="mock", id="mock-1")
NARRATOR = "Aiden Simon"


def test_locate_folds_quotes_dashes_and_spaces_and_maps_back():
    """Checks that locating a quote ignores case, curly quotes, dashes and extra spaces, returns the span in the original text, and returns None for text that is absent or too short."""
    text = C.transcript(NARRATOR)[0]
    start = text.index("I")
    original = text[start:start + 60]
    quote = original.replace("’", "'").replace("—", "-").replace(" ", "  ").upper()
    assert C.locate(f'"{quote}"', NARRATOR) == (start, start + len(original.rstrip()))
    assert C.locate("words that are surely not in this interview", NARRATOR) is None
    assert C.locate("I", NARRATOR) is None


def test_gold_marks_unreviewed_links_provisional_and_applies_reviews(tmp_path):
    """Checks that the gold table has the expected size, marks unreviewed flagged links as provisional, and applies review answers to confirm, correct or unlink them."""
    g = C.gold()
    assert len(g) == 433 and set(g["status"]) <= {"linked", "confirmed", "corrected", "unlinked", "provisional"}
    for name in ("gold_links.csv", "link_review.csv"):
        shutil.copy(C.EXP / name, tmp_path / name)
    review = pd.read_csv(tmp_path / "link_review.csv", dtype=str, keep_default_na=False)
    review[["correct", "corrected_source"]] = ""
    review.to_csv(tmp_path / "link_review.csv", index=False)
    assert (C.gold(tmp_path)["status"] == "provisional").sum() == 52  # every flagged link, before any review
    row = review.iloc[0]
    text = C.transcript(row["narrator"])[0]
    review.loc[0, ["correct", "corrected_source"]] = ["n", text[100:160]]
    review.loc[1, "correct"] = "n"
    review.loc[2, "correct"] = "y"
    review.to_csv(tmp_path / "link_review.csv", index=False)
    C.gold.cache_clear()
    g = C.gold(tmp_path).set_index("sheet_row")
    first, second, third = (g.loc[int(review.loc[i, "sheet_row"])] for i in range(3))
    assert first["status"] == "corrected" and text[first["start"]:first["end"]] == text[100:160].strip()
    assert second["status"] == "unlinked" and second["start"] == -1
    assert third["status"] == "confirmed"


def test_leak_finds_six_word_runs_and_whole_short_notes():
    """Checks that the leak check finds a six-word run of a narrator's own note or a whole short note, and finds nothing in unrelated text."""
    notes = load_notes()
    own = notes.loc[notes["speaker_name"] == NARRATOR, "note_text"].tolist()
    long_note = next(n for n in own if len(C.words(n)) >= 8)
    short_note = next(n for n in own if len(C.words(n)) < 6)
    assert C.leak("context " + " ".join(C.words(long_note)[1:7]) + " context", NARRATOR)
    assert C.leak(f"before {short_note.upper()} after", NARRATOR)
    assert C.leak("nothing from any interview here", NARRATOR) is None


def test_examples_come_from_other_dev_narrators_and_never_repeat_the_target():
    """Checks that the example notes for a narrator come only from other dev narrators and do not leak the narrator's own notes."""
    g = C.gold()
    for narrator in sorted(g["narrator"].unique()):
        ex = C.examples(narrator)
        texts = [t for ts in ex.values() for t in ts]
        assert texts and all(C.leak(t, narrator) is None for t in texts)
        clean = g["note_text"].str.strip().str.strip('"').str.strip()
        others = set(C.DEV) - {narrator}
        assert all(set(g.loc[clean == t, "narrator"]) & others for t in texts)


def test_requests_cover_each_cluster_once_and_pass_the_leakage_check_for_every_narrator():
    """Checks that the requests of a pipeline cover each cluster once with a shared schema and pass the leak check, and that request ids change with the settings."""
    assert sorted(C.CLUSTERS) == sorted(set(load_notes()["cluster"]))
    for narrator in sorted(C.gold()["narrator"].unique()):
        p1 = C.extraction_requests("P1", narrator, MODEL)  # runs check_leakage on every request
        assert sorted(c for r in p1 for c in r["clusters"]) == sorted(C.CLUSTERS)
        assert all(r["schema"] == p1[0]["schema"] for r in p1)  # one schema keeps the cached prefix shared
    p0 = C.extraction_requests("P0", NARRATOR, MODEL)
    assert len(p0) == 1 and p0[0]["id"] == C.extraction_requests("P0", NARRATOR, MODEL)[0]["id"]
    assert p0[0]["id"] != C.extraction_requests("P0", NARRATOR, MODEL, sample=1)[0]["id"]
    assert p0[0]["id"] != C.extraction_requests("P0", NARRATOR, dict(MODEL, id="mock-2"))[0]["id"]


def test_test_narrators_need_the_frozen_prompt_file():
    """Checks that test narrators need the frozen prompt hash and that a wrong hash raises PermissionError."""
    C.check_frozen(C.DEV, frozen_sha256=None)
    with pytest.raises(PermissionError):
        C.check_frozen(["Ash"], frozen_sha256="0" * 64)
    C.check_frozen(["Ash"], frozen_sha256=file_sha256(C.PROMPTS))


def test_picks_drop_unquoted_text_and_dedupe_overlaps():
    """Checks that picks drop quotes that are not in the transcript and keep one of two overlapping picks."""
    req = C.extraction_requests("P0", NARRATOR, MODEL)[0]
    text = C.transcript(NARRATOR)[0]
    a, b = text[500:560], text[510:555]
    details = [dict(quote=a, cluster="Age"), dict(quote=b, cluster="Race"), dict(quote="an invented quote here", cluster="Age")]
    kept, dropped = C.picks([req], [dict(id=req["id"], parsed=dict(details=details))])
    assert len(dropped) == 1 and len(kept) == 1
    assert kept.iloc[0]["cluster"] == "Age" and kept.iloc[0]["score"] == 1.0


def picks_frame(rows):
    """Takes:
        rows: list of dicts of pick fields.
    Returns:
        A table with one row per dict, filled with default narrator, quote, group, pipeline and score.
    Purpose:
        Builds a small picks table for the voting test.
    Variables:
        r: one dict of pick fields.
    """
    return pd.DataFrame([dict(narrator="N", quote="q", group="g", pipeline="P2", score=1.0, **r) for r in rows])


def test_vote_accepts_spans_every_model_picked():
    """Checks that voting accepts only spans that enough models picked and gives them a score, and that one model is enough when the minimum is 1."""
    df = picks_frame([dict(model="a", sample=0, start=0, end=10, cluster="Age"),
                      dict(model="b", sample=0, start=2, end=10, cluster="Age"),
                      dict(model="a", sample=0, start=50, end=60, cluster="Race")])
    v = C.vote(df).sort_values("start")
    assert v["accepted"].tolist() == [True, False] and v["score"].tolist() == [1.0, 0.5]
    assert C.vote(df, min_models=1)["accepted"].all()


def test_scores_cap_and_match_strict_and_semantic():
    """Checks that scoring caps the picks and counts strict and semantic recall, precision and F1 correctly."""
    gold = pd.DataFrame(dict(narrator=["N", "N"], sheet_row=[1, 2], start=[0, 100], end=[20, 120]))
    picks = pd.DataFrame(dict(narrator=["N"] * 3, start=[5, 300, 400], end=[20, 320, 420], score=[0.9, 0.8, 0.1]))
    s = E.scores(picks, gold, mult=1).iloc[0]
    assert s["picks"] == 2 and s["strict_recall"] == 0.5 and s["strict_precision"] == 0.5
    s = E.scores(picks, gold, mult=1, judged={("N", 300, 320, 2)}).iloc[0]
    assert s["semantic_recall"] == 1.0 and s["strict_recall"] == 0.5 and s["semantic_f1"] == 1.0


def test_agreement_and_statistics():
    """Checks the cluster agreement, divergence, deciles, stability, bootstrap interval, sign-flip p value and Holm correction on small cases."""
    a = E.cluster_agreement(["x", "y", "x"], ["x", "y", "y"], labels=["x", "y"])
    assert a["accuracy"] == pytest.approx(2 / 3) and a["confusion"].loc["x", "y"] == 1
    assert E.jsd([1, 1], [1, 1]) == 0 and E.jsd([1, 0], [0, 1]) == pytest.approx(1)
    assert E.deciles([0, 95], [100, 100]).tolist() == [0.5] + [0] * 8 + [0.5]
    assert E.stability([[(0, 10)], [(1, 10)]]) == 1.0 and E.stability([[(0, 10)], [(50, 60)]]) == 0.0
    assert E.bootstrap_ci([1, 1, 1])[1:] == (1.0, 1.0)
    assert E.sign_flip([1, 2, 3], [1, 2, 3]) == 1.0 and E.sign_flip(np.ones(12), np.zeros(12)) < 0.01
    assert E.holm(dict(a=0.01, b=0.04, c=0.03)) == pytest.approx(dict(a=0.03, b=0.06, c=0.06))


def test_api_params_cache_the_transcript_and_constrain_the_output():
    """Checks that the API call marks the transcript as cached, constrains the output to the schema, leaves the judge request uncached and prices cache use correctly."""
    from averagemeout import llm
    model = dict(MODEL, effort="high", max_tokens=1000)
    req = C.extraction_requests("P1", NARRATOR, model)[0]
    p = llm.params(req)
    first, second = p["messages"][0]["content"]
    assert first["cache_control"] == {"type": "ephemeral"} and first["text"] == req["transcript"]
    assert second["text"] == req["task"] and p["output_config"]["format"]["schema"] == req["schema"]
    judge = C.judge_request(NARRATOR, 100, 160, 2, "a note", model)
    assert [b["text"] for b in llm.params(judge)["messages"][0]["content"]] == [judge["task"]]
    usage = dict(input_tokens=1e6, output_tokens=0, cache_creation_input_tokens=0, cache_read_input_tokens=1e6)
    prices = dict(input=4.0, output=20.0, cache_write=5.0, cache_read=0.2)
    assert llm.cost([dict(usage=usage, batch=None), dict(usage=usage, batch="b")], prices) == pytest.approx(4.2 * 1.5)


def test_vllm_records_match_the_api_format():
    """Checks that the vLLM script turns a model output into the same record format as the API, with parsed set to None when the output was cut at the length limit."""
    import importlib.util
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location("run_vllm", C.ROOT / "scripts" / "run_vllm.py")
    run_vllm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_vllm)
    out = SimpleNamespace(prompt_token_ids=[1, 2, 3],
                          outputs=[SimpleNamespace(text='{"details": []}', token_ids=[4, 5], finish_reason="stop")])
    row = run_vllm.record("abc", out, "org/model")
    assert row["parsed"] == {"details": []} and row["usage"] == dict(input_tokens=3, output_tokens=2)
    out.outputs[0].finish_reason = "length"
    assert run_vllm.record("abc", out, "org/model")["parsed"] is None


def test_review_cards_round_trip(tmp_path):
    """Checks that the review cards fit the sheet width and that filling in answers and reading them back gives all 50 yes answers."""
    import csv
    import importlib.util
    spec = importlib.util.spec_from_file_location("review_sheets", C.ROOT / "scripts" / "review_sheets.py")
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    rows = R.judge_cards()
    assert all(len(r[1]) <= R.WIDTH for r in rows if len(r) > 1 and not r[1].startswith("="))
    for r in rows:
        if r and r[0] == "→ Same fact? y/n":
            r[1:] = ["Yes"]
    path = tmp_path / "filled.csv"
    csv.writer(open(path, "w", encoding="utf-8", newline=""), lineterminator="\n").writerows(rows)
    got = R.answers(path)
    assert len(got) == 50 and {R.yes_no(a["same_fact"]) for a in got.values()} == {"y"}


def test_semantic_matches_count_only_a_runs_own_candidates(tmp_path):
    """Checks that a semantic match counts only for the run that proposed that candidate span."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("evaluate_collection", C.ROOT / "scripts" / "evaluate_collection.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    pd.DataFrame(dict(narrator=["N", "N"], start=[0, 50], end=[10, 60], sheet_row=[1, 1], same_fact=[True, True])
                 ).to_csv(tmp_path / "judged.csv", index=False)
    pd.DataFrame(dict(run=["A", "B"], sample=[0, 0], narrator=["N", "N"], start=[0, 50], end=[10, 60], sheet_row=[1, 1])
                 ).to_csv(tmp_path / "judge_candidates.csv", index=False)
    pairs = ev.judged(tmp_path)  # B's yes pair (50, 60) must not count for A, even if A also picked that span
    assert pairs[("A", 0)] == {("N", 0, 10, 1)} and pairs[("B", 0)] == {("N", 50, 60, 1)}

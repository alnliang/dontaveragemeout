import csv

from averagemeout import transcripts as T
from averagemeout.data import ROOT

COVER = "NEW YORK CITY TRANS ORAL HISTORY PROJECT\nINTERVIEW TRANSCRIPT\nJANE DOE\nInterviewer: Pat Smtih\n"
PAGE2 = ("NYC TOHP Transcript #999: Jane Doe - Page 2 (of 3) \n"
         "Pat \nSmith: Hello, please tell me your name. \n \n"
         "Jane \nDoe: My name is Jane, I grew up in a self-\ncontained town and I was ex-\ncommunicated once. \n")
PAGE3 = "NYC TOHP Transcript #999: Jane Doe - Page 3 (of 3) \nSmith: And your gender? \nDoe: I’m nonbinary—mostly. \n"


def test_parse_strips_headers_rejoins_labels_and_tolerates_name_typos():
    text, turns = T.parse([COVER, PAGE2, PAGE3], "Jane Doe")
    assert "NYC TOHP" not in text
    assert [(t["label"], t["role"]) for t in turns] == [("Pat Smith", "interviewer"), ("Jane Doe", "narrator"),
                                                        ("Smith", "interviewer"), ("Doe", "narrator")]
    spoken = [text[t["start"]:t["end"]] for t in turns]
    assert spoken[1] == "My name is Jane, I grew up in a self-contained town and I was ex-communicated once."
    assert spoken[3] == "I’m nonbinary—mostly."


def test_fold_maps_back_to_original_offsets():
    text = "I’m  “Mostly”\nmasculine…"
    folded, index = T.fold_with_map(text)
    assert folded == 'i\'m "mostly" masculine...'
    i = folded.index("masculine")
    assert text[index[i]:index[i + len("masculine") - 1] + 1] == "masculine"


def test_committed_transcripts_have_both_speakers_and_valid_offsets():
    rows = [r for r in csv.DictReader(open(ROOT / "data/transcripts/manifest.csv", encoding="utf-8")) if r["pages"]]
    assert len(rows) == 52 and sum(r["status"] == "gold" for r in rows) == 17
    for r in rows:
        sid = T.slug(r["narrator"])
        text = (ROOT / "data/transcripts/text" / f"{sid}.txt").read_text(encoding="utf-8")
        turns = list(csv.DictReader(open(ROOT / "data/transcripts/turns" / f"{sid}.csv", encoding="utf-8")))
        roles = {t["role"] for t in turns}
        assert {"narrator", "interviewer"} <= roles, r["narrator"]
        assert all(0 <= int(t["start"]) <= int(t["end"]) <= len(text) for t in turns), r["narrator"]

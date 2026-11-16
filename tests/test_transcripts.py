"""Checks the transcript parser for the notes data expansion (silver notes from transcripts).

This file checks that page headers are removed, split speaker labels are rejoined, name typos are tolerated and
hyphenated line breaks are healed, that folded text maps back to the original positions, and that the committed
transcripts have both speakers and valid offsets. Input is three invented pages and the real transcript folder,
which is only read. Nothing is written.

Names:
    COVER: invented cover page of a transcript.
    PAGE2: invented second page with line breaks and a split speaker label.
    PAGE3: invented third page with a curly apostrophe and a dash.
"""
import csv

from averagemeout import transcripts as T
from averagemeout.data import ROOT

COVER = "NEW YORK CITY TRANS ORAL HISTORY PROJECT\nINTERVIEW TRANSCRIPT\nJANE DOE\nInterviewer: Pat Smtih\n"
PAGE2 = ("NYC TOHP Transcript #999: Jane Doe - Page 2 (of 3) \n"
         "Pat \nSmith: Hello, please tell me your name. \n \n"
         "Jane \nDoe: My name is Jane, I grew up in a self-\ncontained town and I was ex-\ncommunicated once. \n")
PAGE3 = "NYC TOHP Transcript #999: Jane Doe - Page 3 (of 3) \nSmith: And your gender? \nDoe: I’m nonbinary—mostly. \n"


def test_parse_strips_headers_rejoins_labels_and_tolerates_name_typos():
    """Checks that parsing strips page headers, rejoins split labels and hyphenated words, and tolerates name typos when finding speakers."""
    text, turns = T.parse([COVER, PAGE2, PAGE3], "Jane Doe")
    assert "NYC TOHP" not in text
    assert [(t["label"], t["role"]) for t in turns] == [("Pat Smith", "interviewer"), ("Jane Doe", "narrator"),
                                                        ("Smith", "interviewer"), ("Doe", "narrator")]
    spoken = [text[t["start"]:t["end"]] for t in turns]
    assert spoken[1] == "My name is Jane, I grew up in a self-contained town and I was ex-communicated once."
    assert spoken[3] == "I’m nonbinary—mostly."


def test_fold_maps_back_to_original_offsets():
    """Checks that folded text maps each position back to the right position in the original text."""
    text = "I’m  “Mostly”\nmasculine…"
    folded, index = T.fold_with_map(text)
    assert folded == 'i\'m "mostly" masculine...'
    i = folded.index("masculine")
    assert text[index[i]:index[i + len("masculine") - 1] + 1] == "masculine"


def test_committed_transcripts_have_both_speakers_and_valid_offsets():
    """Checks that the committed transcripts have a narrator and an interviewer in every turn file and that all turn offsets lie inside the text."""
    rows = [r for r in csv.DictReader(open(ROOT / "data/transcripts/manifest.csv", encoding="utf-8")) if r["pages"]]
    assert len(rows) == 52 and sum(r["status"] == "gold" for r in rows) == 17
    for r in rows:
        sid = T.slug(r["narrator"])
        text = (ROOT / "data/transcripts/text" / f"{sid}.txt").read_text(encoding="utf-8")
        turns = list(csv.DictReader(open(ROOT / "data/transcripts/turns" / f"{sid}.csv", encoding="utf-8")))
        roles = {t["role"] for t in turns}
        assert {"narrator", "interviewer"} <= roles, r["narrator"]
        assert all(0 <= int(t["start"]) <= int(t["end"]) <= len(text) for t in turns), r["narrator"]

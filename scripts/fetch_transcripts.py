"""Downloads the transcript PDFs listed in the manifest and writes clean text and speaker turns, for the notes data expansion (silver notes from transcripts).
PDFs are cached and not committed; text and turns are produced by transcripts.parse.
Input: data/transcripts/manifest.csv (rows whose status is gold or starts with candidate). Output: data/transcripts/pdf, text and turns files, and the manifest rewritten with PDF hash, page count, turn counts and narrator word count.
Names:
    DIR: the transcripts folder.
    STATS: the statistics columns added to the manifest."""
import csv
import hashlib
import time
from pathlib import Path

import fitz
import requests

from averagemeout import transcripts as T
from averagemeout.data import ROOT

DIR = ROOT / "data" / "transcripts"
STATS = ["pdf_sha256", "pages", "turns_narrator", "turns_interviewer", "turns_other", "narrator_words"]


def fetch(url, path):
    """Takes:
        url: where to download from.
        path: where the PDF is cached.
    Returns:
        The PDF bytes.
    Purpose:
        Downloads a PDF once, waiting one second after each download, and reads it from the cache after that.
    Errors:
        A failed download (an HTTP error status or a timeout) raises and stops the run.
    Variables:
        r: the download response."""
    if not path.exists():
        r = requests.get(url, timeout=120, headers={"User-Agent": "CSCI 618 research (dontaveragemeout)"})
        r.raise_for_status()
        path.write_bytes(r.content)
        time.sleep(1)
    return path.read_bytes()


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing.
    Purpose:
        For each gold or candidate row, fetches the PDF, writes its text and turns, adds statistics to the row, then rewrites the manifest.
    Variables:
        rows: the manifest rows.
        sub: a subfolder name to create.
        row: one manifest row.
        sid: the narrator's file name stem.
        pdf: the PDF bytes.
        pages: the text of each page.
        p: one page.
        text: the cleaned transcript text.
        turns: the speaker turns.
        f: an open file.
        w: a CSV writer.
        roles: the role of each turn.
        t: one turn.
        fields: the manifest columns.
        k: a statistics column name."""
    rows = list(csv.DictReader(open(DIR / "manifest.csv", encoding="utf-8")))
    for sub in ("pdf", "text", "turns"):
        (DIR / sub).mkdir(parents=True, exist_ok=True)
    for row in rows:
        if not (row["status"] == "gold" or row["status"].startswith("candidate")):
            continue
        sid = T.slug(row["narrator"])
        pdf = fetch(row["url"], DIR / "pdf" / f"{sid}.pdf")
        pages = [p.get_text() for p in fitz.open(stream=pdf, filetype="pdf")]
        text, turns = T.parse(pages, row["narrator"])
        (DIR / "text" / f"{sid}.txt").write_text(text, encoding="utf-8")
        with open(DIR / "turns" / f"{sid}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["label", "role", "start", "end"], lineterminator="\n")
            w.writeheader()
            w.writerows(turns)
        roles = [t["role"] for t in turns]
        row |= dict(pdf_sha256=hashlib.sha256(pdf).hexdigest(), pages=len(pages),
                    turns_narrator=roles.count("narrator"), turns_interviewer=roles.count("interviewer"),
                    turns_other=roles.count("other"),
                    narrator_words=sum(len(text[t["start"]:t["end"]].split()) for t in turns if t["role"] == "narrator"))
        print(f"{row['narrator']}: {row['pages']} pages, turns n/i/o {row['turns_narrator']}/{row['turns_interviewer']}/"
              f"{row['turns_other']}, {row['narrator_words']} narrator words")
    fields = list(rows[0]) + [k for k in STATS if k not in rows[0]]
    with open(DIR / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

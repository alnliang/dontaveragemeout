"""Build a wrapping, per-speaker GitHub reading view of the source review CSV."""
import argparse
import csv
from html import escape
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "data/annotations/identity_meanings_template.csv"
DEFAULT_OUT = ROOT / "data/annotations/identity_meanings_review.md"


def paragraph(text):
    # HTML escapes preserve literal quotes/brackets without interpreting source
    # text as Markdown. Paragraphs wrap; existing line breaks remain visible.
    return "<p>" + escape(text).replace("\n", "<br>\n") + "</p>"


def render(rows):
    parts = [
        "# Identity descriptions: readable review",
        "This view wraps the text and gives each speaker a separate section.",
        "The full wording is the primary record. Short identity terms are an "
        "index, not a complete account of a person's identity or a position "
        "on a gender spectrum.",
        "Edit [the source CSV](identity_meanings_template.csv), then regenerate "
        "this view with `python scripts/render_identity_review.py`. This page is "
        "a reading view, not a second dataset. See the [column guide](README.md).",
    ]
    for row in rows:
        parts.extend([
            "## " + escape(row["speaker_name"]),
            "**Description (" + escape(row["text_type"].lower()) + "):**",
            paragraph(row["text"]),
            "**Identity terms:** " + escape(row["identity_terms"] or "Not yet annotated"),
            "**Review status:** " + escape(row["review_status"]),
            "**Text ID:** `" + row["text_id"] + "`",
        ])
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    with args.csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(rows), encoding="utf-8")
    print(f"Wrote {len(rows)} speaker sections to {args.out}")


if __name__ == "__main__":
    main()

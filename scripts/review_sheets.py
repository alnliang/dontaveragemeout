"""Review sheets for people: card-layout CSVs to upload to Google Sheets, and reading the answers back.

build: writes link_review_cards.csv and judge_check_cards.csv to --out. Column A holds short labels and column B the
       text, wrapped into rows of at most 105 characters, so Google Sheets shows every line without any formatting.
build fallback --part N: writes only fallback_check_N_cards.csv, the person check of the judge's answers.
build fallback --part N --labeler NAME: a second person's blind copy of 50 random pairs of part N (the overlap both
       people label). Creates fallback_check_N_NAME.csv if it doesn't exist; apply with the same --labeler, then
       judge_collection.py people --part N --labeler NAME. Only fallback_check_N.csv counts in scoring.
build judge --round N --labeler NAME: a second person's blind copy of round N. Creates judge_check_N_NAME.csv (the same
       pairs, shuffled, no answers) if it doesn't exist and writes only its cards; apply with the same --labeler.
build blind: writes only blind_check_cards.csv, the finalists' blind check (blind_check.py build makes the pairs).
apply link|judge|fallback|blind <export.csv>: copies the answers from a sheet downloaded as CSV into
       data/expansion/link_review.csv (correct, corrected_source), judge_check.csv or fallback_check_N.csv (same_fact), or blind_check.csv (include, cluster).
       An answer may sit in the next cell or be typed into the label cell itself ("→ Same fact? y").
       Refuses a sheet whose items aren't the file's, in the file's order (e.g. the other person's copy), and lists
       the items left unanswered.
"""
import argparse
import csv
import re
import textwrap
from pathlib import Path

from averagemeout import collection as C
from averagemeout.data import ROOT, read_csv_exact

EXP = ROOT / "data" / "expansion"
WIDTH = 105
ANSWER = {"→ Right? y/n": "correct", "→ If n, paste": "corrected_source", "→ Same fact? y/n": "same_fact",
          "→ Include? y/n": "include", "→ Which cluster?": "cluster"}
# What counts as the same fact, set by the team after judge checks 1 and 2 (shown on the judge-check sheet).
RULES = [
    "1. The quote itself must hold the fact. The conversation around it can show what the quote refers to, but it "
    "can't supply the fact. A quote that is only the interviewer's question (e.g. \"What pronouns do you use?\") "
    "doesn't count, even when the narrator's answer comes right after it.",
    "2. A fact the quote clearly implies counts, if a careful reader would draw it from the quote without guessing: "
    "\"I was too white for the black kids and too black for the white kids\" implies \"I am black\".",
    "3. Part of the note is enough: a quote that states the note's main fact, one instance of it, or one of the facts "
    "it combines counts, even without the note's other details. \"I'm very much a Tumblr person\" counts for \"I'm "
    "very much a Tumblr person, though I use little social media because I feel much of it can be somewhat fake\". "
    "But a different claim on the same topic doesn't count: \"I was a lot more intellectual than the kids I went to "
    "school with\" doesn't state \"I was always ahead of the other kids in reading tests\".",
]


def lines(text):
    """Wrapped lines, keeping the transcript's own line breaks (one dialogue turn per paragraph)."""
    out = []
    for para in text.split("\n"):
        if para.strip():
            out += textwrap.wrap(para.strip(), WIDTH, break_long_words=False, break_on_hyphens=False)
    return out or [""]


def block(label, text):
    return [[label if i == 0 else "", line] for i, line in enumerate(lines(text))]


def around(text, width):
    """(before, the [[ ]]-marked span, after), with at most `width` characters on each side, cut at spaces."""
    a, b = text.index("[["), text.index("]]")
    before, after = text[:a], text[b + 2:]
    if len(before) > width:
        before = "… " + before[-width:].split(" ", 1)[-1]
    if len(after) > width:
        after = after[:width].rsplit(" ", 1)[0] + " …"
    return before.strip(), text[a + 2:b].strip(), after.strip()


def link_cards():
    lr = read_csv_exact(EXP / "link_review.csv")
    urls = read_csv_exact(ROOT / "data" / "transcripts" / "manifest.csv").set_index("narrator")["url"]
    rows = [["HOW TO", "Each item pairs one of our notes with the transcript passage the computer matched it to."],
            ["", "1. Read 'Our note' and the MATCHED passage (with a little of the conversation before and after it)."],
            ["", "2. In the '→ Right? y/n' row, type y if the note comes from that passage, n if it doesn't."],
            ["", "3. If n: paste the passage the note does come from into the '→ If n, paste' row (copy it from"],
            ["", "    the text around it or the transcript PDF), or leave it empty if the transcript has no source for "
                 "the note."],
            ["", "Leave the ID rows as they are."], [], []]
    for i, r in enumerate(lr.to_dict("records"), start=1):
        before, span, after = around(r["proposed_source_in_context"], 110)
        rows.append([f"ITEM {i} of {len(lr)}", f"{r['narrator']}  ·  {r['cluster']}"])
        rows += block("Our note", r["note_text"].strip())
        rows += block("(before)", before) + block("MATCHED", span) + block("(after)", after)
        rows += [["→ Right? y/n", ""], ["→ If n, paste", ""],
                 ["Transcript", f'=HYPERLINK("{urls[r["narrator"]]}", "open the transcript PDF")'],
                 ["ID", r["sheet_row"]], []]
    return rows


def judge_file(round_, labeler=""):
    return EXP / (("judge_check" if round_ == 1 else f"judge_check_{round_}") + (f"_{labeler}" if labeler else "") + ".csv")


def second_labeler_file(round_, labeler, seed=618):
    """A second person's copy of a judge check: the same pairs in a new random order, with no answers."""
    path = judge_file(round_, labeler)
    if not path.exists():
        df = read_csv_exact(judge_file(round_)).assign(same_fact="")
        df.sample(frac=1, random_state=seed).to_csv(path, index=False)
    return path


def fallback_file(part, labeler=""):
    return EXP / (f"fallback_check_{part}" + (f"_{labeler}" if labeler else "") + ".csv")


def fallback_overlap_file(part, labeler, n=50, seed=618):
    """A second person's copy of n random pairs from a fallback check, with no answers."""
    path = fallback_file(part, labeler)
    if not path.exists():
        df = read_csv_exact(fallback_file(part)).assign(same_fact="")
        df.sample(n=min(n, len(df)), random_state=seed).to_csv(path, index=False)
    return path


def judge_cards(round_=1, path=None):
    jc = read_csv_exact(path or judge_file(round_))
    how = ["Each item pairs one of our notes with a quote a pipeline picked from the same interview. The rows before "
           "and after show the conversation around the quote. Please judge from these rows only.",
           "In the '→ Same fact? y/n' row, type y if the quote states or clearly implies the note's fact under these "
           "rules (the wording can differ), n if it doesn't:", *RULES, "Leave the ID rows as they are."]
    rows = [row for i, t in enumerate(how) for row in block("" if i else "HOW TO", t)] + [[], []]
    for i, r in enumerate(jc.to_dict("records"), start=1):
        # the same 300 characters of context on each side that the judge sees
        before, quote, after = around(C.passage(r["narrator"], int(r["start"]), int(r["end"])), 300)
        rows.append([f"ITEM {i} of {len(jc)}", r["narrator"]])
        rows += block("Our note", r["note_text"].strip())
        rows += block("(before)", before) + block("QUOTE", quote) + block("(after)", after)
        rows += [["→ Same fact? y/n", ""], ["ID", f"{r['sheet_row']} / {r['start']} / {r['end']}"], []]
    return rows


def blind_cards(path=None):
    """The finalists' blind check: pipeline-only picks mixed with hand-picked notes, sources hidden (section 5)."""
    bc = read_csv_exact(path or EXP / "blind_check.csv")
    how = ["Each item is a quote from an interview: either one our team picked or one a pipeline picked. Which it is "
           "stays hidden. The rows before and after show the conversation around the quote.",
           "In the '→ Include? y/n' row, type y if you would add this quote to the dataset as a note about the narrator, "
           "n if you wouldn't.",
           "If y, type the cluster it belongs to in the '→ Which cluster?' row, by number or name:",
           *(f"{i}. {c}" for i, c in enumerate(C.CLUSTERS, start=1)), "Leave the ID rows as they are."]
    rows = [row for i, t in enumerate(how) for row in block("" if i else "HOW TO", t)] + [[], []]
    for r in bc.to_dict("records"):
        before, quote, after = around(C.passage(r["narrator"], int(r["start"]), int(r["end"])), 300)
        rows.append([f"ITEM {r['item']} of {len(bc)}", r["narrator"]])
        rows += block("(before)", before) + block("QUOTE", quote) + block("(after)", after)
        rows += [["→ Include? y/n", ""], ["→ Which cluster?", ""], ["ID", r["item"]], []]
    return rows


def cluster_name(value):
    """A cluster typed by number or name (any case), or the value unchanged if it is neither."""
    v = value.strip()
    if v.isdigit() and 1 <= int(v) <= len(C.CLUSTERS):
        return C.CLUSTERS[int(v) - 1]
    return next((c for c in C.CLUSTERS if c.lower() == v.lower()), v)


def answers(path):
    """{ID cell: {column: answer}} from a downloaded card sheet; an answer is the first non-empty cell after the label."""
    out, current = {}, {}
    for row in csv.reader(open(path, encoding="utf-8", newline="")):
        label = row[0].strip() if row else ""
        rest = [c.strip() for c in row[1:] if c.strip()]
        typed = next((k for k in ANSWER if "?" in k and label.startswith(k.split("?")[0] + "?") and label != k), None)
        if label.startswith("ITEM "):
            current = {}
        elif label in ANSWER:
            current[ANSWER[label]] = rest[0] if rest else ""
        elif typed and ANSWER[typed] == "cluster":
            current["cluster"] = rest[0] if rest else label.split("?", 1)[1].strip()
        elif typed:  # the answer was typed into the label cell, e.g. "→ Same fact? y" or "→ Same fact? y/n n"
            words = [w for w in re.split(r"[^a-z/]+", label.split("?", 1)[1].lower()) if w and w != "y/n"]
            inline = next((w for w in words if w in ("y", "n", "yes", "no")), " ".join(words))
            current[ANSWER[typed]] = rest[0] if rest and yes_no(rest[0]) in ("y", "n") else inline
        elif label == "ID":
            if rest[0] in out:  # e.g. another person's cards pasted into the sheet: whose answer counts is unclear
                raise SystemExit(f"{path} has item {rest[0]} more than once; is another sheet pasted into it?")
            out[rest[0]], current = current, {}
    return out


def yes_no(value):
    v = value.strip().lower()
    return "y" if v in ("y", "yes") else "n" if v in ("n", "no") else value.strip()


def apply(kind, path, round_=1, part=1, labeler=""):
    if labeler and kind == "link":
        raise SystemExit("--labeler is only for a second person's copy of a judge check or a fallback check")
    got = answers(path)
    if labeler and kind == "blind":
        raise SystemExit("--labeler is only for a second person's copy of a judge check or a fallback check")
    name = {"link": "link_review.csv", "judge": judge_file(round_, labeler).name,
            "fallback": fallback_file(part, labeler).name, "blind": "blind_check.csv"}[kind]
    df = read_csv_exact(EXP / name)
    ids = df["sheet_row"] if kind == "link" else df["item"] if kind == "blind" else \
        df["sheet_row"] + " / " + df["start"] + " / " + df["end"]
    if list(got) != list(ids):  # a sheet made from another file, e.g. the other person's copy of the same check
        missing, extra = sorted(set(ids) - set(got)), sorted(set(got) - set(ids))
        why = [f"{len(missing)} of {name}'s items aren't in it, e.g. {missing[:3]}"] if missing else []
        why += [f"{len(extra)} of its items aren't in {name}, e.g. {extra[:3]}"] if extra else []
        raise SystemExit(f"{path} isn't the sheet made from {name}: {'; '.join(why) or 'it has the same items in another order'}. "
                         f"Is it another person's copy, or another round or part? (--labeler, --round and --part pick the file)")
    cols = {"link": ("correct", "corrected_source"), "blind": ("include", "cluster")}.get(kind, ("same_fact",))
    for col in cols:
        df[col] = [got[i].get(col, "") for i in ids]
        if col == "cluster":
            df[col] = df[col].map(cluster_name)
            bad = sorted(set(df[col]) - set(C.CLUSTERS) - {""})
            if bad:
                raise SystemExit(f"clusters that aren't on the list in {path}: {bad[:5]}; fix them in the sheet and download again")
        elif col != "corrected_source":
            df[col] = df[col].map(yes_no)
            bad = sorted(set(df[col]) - {"y", "n", ""})
            if bad:
                raise SystemExit(f"answers that aren't y or n in {path}: {bad[:5]}; fix them in the sheet and download again")
    df.to_csv(EXP / name, index=False)
    answered = [c for c in df.columns if c in ("correct", "same_fact", "include")][0]
    print(f"{name}: {(df[answered] != '').sum()} of {len(df)} answered; "
          f"values {df[answered].value_counts().to_dict()}")
    blank = [str(i) for i, v in enumerate(df[answered], start=1) if v == ""]  # the sheet's ITEM numbers
    if blank:
        print(f"{len(blank)} unanswered: ITEM {', '.join(blank[:30])}{' …' if len(blank) > 30 else ''} "
              f"(answer them in the sheet, download it again and rerun apply)")
    if kind == "link":
        C.gold.cache_clear()
        g = C.gold()  # raises if a corrected source is not verbatim in its transcript
        print(g["status"].value_counts().to_dict())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["build", "apply"])
    ap.add_argument("kind", nargs="?", choices=["link", "judge", "fallback", "blind"])
    ap.add_argument("export", nargs="?", help="the sheet downloaded as CSV (apply)")
    ap.add_argument("--out", default=".", help="folder for the built CSVs")
    ap.add_argument("--round", type=int, default=1, help="which judge check (1 = judge_check.csv)")
    ap.add_argument("--part", type=int, default=1, help="which fallback check (fallback_check_N.csv)")
    ap.add_argument("--labeler", default="", help="a second person's blind copy of a judge check or fallback part (..._NAME.csv)")
    args = ap.parse_args()
    if args.action == "build" and args.kind == "judge" and args.labeler:
        path = second_labeler_file(args.round, args.labeler)
        with open(Path(args.out) / f"{path.stem}_cards.csv", "w", encoding="utf-8", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(judge_cards(path=path))
        return
    if args.action == "build" and args.kind == "fallback":
        path = fallback_overlap_file(args.part, args.labeler) if args.labeler else fallback_file(args.part)
        with open(Path(args.out) / f"{path.stem}_cards.csv", "w", encoding="utf-8", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(judge_cards(path=path))
        return
    if args.action == "build" and args.kind == "blind":
        with open(Path(args.out) / "blind_check_cards.csv", "w", encoding="utf-8", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(blind_cards())
        return
    if args.action == "build":
        judge_name = "judge_check_cards.csv" if args.round == 1 else f"judge_check_{args.round}_cards.csv"
        for name, rows in (("link_review_cards.csv", link_cards()), (judge_name, judge_cards(args.round))):
            with open(Path(args.out) / name, "w", encoding="utf-8", newline="") as f:
                csv.writer(f, lineterminator="\n").writerows(rows)
        return
    apply(args.kind, args.export, args.round, args.part, args.labeler)


if __name__ == "__main__":
    main()

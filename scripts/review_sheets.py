"""Builds card-layout review sheets for people to fill in on Google Sheets, and reads their answers back into the repo.
It belongs to the notes data expansion (silver notes from transcripts), where people check the matching of notes to transcript passages, the judge's answers and the finalists' picks.
The action "build" writes CSV files of cards to --out: link_review_cards.csv and judge_check_cards.csv, or with a kind (judge with --round and --labeler, fallback with --part and --labeler, or blind) only the cards of that check. Column A holds short labels and column B the text, wrapped to at most 105 characters, so Sheets shows every line without formatting.
The action "apply" (kind link, judge, fallback or blind, plus the sheet downloaded as CSV) copies the answers into data/expansion/link_review.csv, judge_check.csv, fallback_check_N.csv or blind_check.csv. It refuses a sheet whose items are not the file's, in the file's order, and lists the items left unanswered.
A second person's copy (--labeler NAME) has no answers: for a judge check it holds all the pairs in a new order, and for a fallback check it holds 50 random pairs that both people label. Only the main file counts in scoring.

Names:
    EXP: folder data/expansion that holds the check files.
    WIDTH: most characters in one row of text.
    ANSWER: maps the label of an answer row to the column it fills.
    RULES: the team's rules for what counts as the same fact, shown on the judge-check sheet.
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
    """Takes:
        text: text to wrap, with one dialogue turn per line.
    Returns:
        A list of strings, each at most WIDTH characters; a list with one empty string if there is no text.
    Purpose:
        Wraps text for one sheet column, keeping the transcript's own line breaks.
    Variables:
        out: the wrapped lines so far.
        para: one line of the input text.
    """
    out = []
    for para in text.split("\n"):
        if para.strip():
            out += textwrap.wrap(para.strip(), WIDTH, break_long_words=False, break_on_hyphens=False)
    return out or [""]


def block(label, text):
    """Takes:
        label: short label for column A.
        text: text for column B.
    Returns:
        A list of two-cell rows, with the label only on the first row.
    Purpose:
        Lays out one labelled text as sheet rows.
    Variables:
        i: position of the line.
        line: one wrapped line.
    """
    return [[label if i == 0 else "", line] for i, line in enumerate(lines(text))]


def around(text, width):
    """Takes:
        text: text with one span marked by [[ and ]].
        width: most characters to keep on each side of the span.
    Returns:
        A tuple of three strings: the text before the span, the marked span, and the text after it.
    Purpose:
        Cuts a passage down to the span and a little context, cut at spaces. Cut sides start or end with an ellipsis.
    Variables:
        a: position of the opening [[ .
        b: position of the closing ]] .
        before: the text before the span.
        after: the text after the span.
    """
    a, b = text.index("[["), text.index("]]")
    before, after = text[:a], text[b + 2:]
    if len(before) > width:
        before = "… " + before[-width:].split(" ", 1)[-1]
    if len(after) > width:
        after = after[:width].rsplit(" ", 1)[0] + " …"
    return before.strip(), text[a + 2:b].strip(), after.strip()


def link_cards():
    """Takes:
        Nothing.
    Returns:
        A list of rows (lists of cells) for the link review sheet.
    Purpose:
        Builds the cards where a person checks that each note comes from the transcript passage it was matched to.
    Variables:
        lr: the link review table.
        urls: transcript link by narrator.
        rows: the sheet rows, starting with the instructions.
        i: item number, from 1.
        r: one link review row as a dict.
        before: context before the matched passage.
        span: the matched passage.
        after: context after the matched passage.
    """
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
    """Takes:
        round_: judge check number; 1 is the first check.
        labeler: name of a second person, or empty for the main file.
    Returns:
        The path of the judge check file in data/expansion.
    Purpose:
        Gives the file name of a judge check round for one person.
    """
    return EXP / (("judge_check" if round_ == 1 else f"judge_check_{round_}") + (f"_{labeler}" if labeler else "") + ".csv")


def second_labeler_file(round_, labeler, seed=618):
    """Takes:
        round_: judge check number.
        labeler: name of the second person.
        seed: seed for the shuffle, so the order repeats.
    Returns:
        The path of the second person's copy.
    Purpose:
        Makes a second person's copy of a judge check if it is missing: the same pairs in a new random order, with no answers.
    Variables:
        path: file of the second person's copy.
        df: the main check's pairs with the answers cleared.
    """
    path = judge_file(round_, labeler)
    if not path.exists():
        df = read_csv_exact(judge_file(round_)).assign(same_fact="")
        df.sample(frac=1, random_state=seed).to_csv(path, index=False)
    return path


def fallback_file(part, labeler=""):
    """Takes:
        part: fallback check number.
        labeler: name of a second person, or empty for the main file.
    Returns:
        The path of the fallback check file in data/expansion.
    Purpose:
        Gives the file name of a fallback check part for one person.
    """
    return EXP / (f"fallback_check_{part}" + (f"_{labeler}" if labeler else "") + ".csv")


def fallback_overlap_file(part, labeler, n=50, seed=618):
    """Takes:
        part: fallback check number.
        labeler: name of the second person.
        n: how many pairs to copy.
        seed: seed for the random pick, so it repeats.
    Returns:
        The path of the second person's copy.
    Purpose:
        Makes a second person's copy of n random pairs from a fallback check if it is missing, with no answers. These pairs are the overlap both people label.
    Variables:
        path: file of the second person's copy.
        df: the main check's pairs with the answers cleared.
    """
    path = fallback_file(part, labeler)
    if not path.exists():
        df = read_csv_exact(fallback_file(part)).assign(same_fact="")
        df.sample(n=min(n, len(df)), random_state=seed).to_csv(path, index=False)
    return path


def judge_cards(round_=1, path=None):
    """Takes:
        round_: judge check number, used when path is not given.
        path: check file to build cards from, or None for the round's main file.
    Returns:
        A list of rows (lists of cells) for the judge check sheet.
    Purpose:
        Builds the cards where a person says whether a pipeline's quote states the same fact as one of our notes. Context is the same 300 characters each side that the judge sees.
    Variables:
        jc: the check table.
        how: the instruction paragraphs, including the rules.
        rows: the sheet rows.
        i: item number, or the paragraph position while building the instructions.
        t: one instruction paragraph.
        row: one sheet row.
        r: one check row as a dict.
        before: context before the quote.
        quote: the quote.
        after: context after the quote.
    """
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
    """Takes:
        path: check file to build cards from, or None for data/expansion/blind_check.csv.
    Returns:
        A list of rows (lists of cells) for the blind check sheet.
    Purpose:
        Builds the finalists' blind check cards: pipeline-only picks mixed with hand-picked notes, sources hidden (section 5).
    Variables:
        bc: the check table.
        how: the instruction paragraphs, including the cluster list.
        rows: the sheet rows.
        i: position of an instruction paragraph or a cluster number.
        t: one instruction paragraph.
        c: one cluster name.
        row: one sheet row.
        r: one check row as a dict.
        before: context before the quote.
        quote: the quote.
        after: context after the quote.
    """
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
    """Takes:
        value: the cluster as typed in the sheet.
    Returns:
        The cluster name; the typed value unchanged if it is neither a valid number nor a known name.
    Purpose:
        Accepts a cluster typed by number or by name in any case.
    Variables:
        v: the typed value without surrounding spaces.
        c: one known cluster name.
    """
    v = value.strip()
    if v.isdigit() and 1 <= int(v) <= len(C.CLUSTERS):
        return C.CLUSTERS[int(v) - 1]
    return next((c for c in C.CLUSTERS if c.lower() == v.lower()), v)


def answers(path):
    """Takes:
        path: a card sheet downloaded as CSV.
    Returns:
        A dict from each item's ID cell to a dict of column name and answer. An answer is the first non-empty cell after its label, or text typed into the label cell itself.
    Purpose:
        Reads people's answers back from a card sheet.
    Errors:
        Raises SystemExit if an ID appears twice, since another person's sheet may have been pasted in; the run stops.
    Variables:
        out: the answers by ID.
        current: the answers of the item being read.
        row: one sheet row.
        label: the row's first cell.
        rest: the row's other non-empty cells.
        typed: the answer label that this label starts with, when the answer was typed into the label cell.
        k: one known answer label.
        c: one cell in the row.
        words: the words typed after the question mark.
        w: one word.
        inline: the answer typed into the label cell.
    """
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
    """Takes:
        value: an answer typed in the sheet.
    Returns:
        "y" or "n" for yes or no answers in any case; otherwise the value without surrounding spaces.
    Purpose:
        Normalises a yes or no answer.
    Variables:
        v: the value in lower case without surrounding spaces.
    """
    v = value.strip().lower()
    return "y" if v in ("y", "yes") else "n" if v in ("n", "no") else value.strip()


def apply(kind, path, round_=1, part=1, labeler=""):
    """Takes:
        kind: which check: link, judge, fallback or blind.
        path: the answered sheet downloaded as CSV.
        round_: judge check number.
        part: fallback check number.
        labeler: name of a second person, for a judge or fallback copy.
    Returns:
        Nothing.
    Purpose:
        Copies the answers from the sheet into the check file in data/expansion and prints how many were answered and which are missing. For link it also reloads the gold notes to check the corrected sources.
    Errors:
        Raises SystemExit if --labeler is used with link or blind, if the sheet's items are not the file's items in the file's order, or if a cluster or yes or no answer is not valid; nothing is written. C.gold() raises if a corrected source is not verbatim in its transcript.
    Variables:
        got: the answers read from the sheet, by ID.
        name: file name of the check file.
        df: the check file's table.
        ids: the IDs of the items, in the file's order.
        missing: IDs in the file but not in the sheet.
        extra: IDs in the sheet but not in the file.
        why: the reasons the sheet does not match.
        cols: the columns to fill.
        col: the column being filled.
        i: an item ID, or an item number when listing unanswered items.
        bad: invalid answers in the column.
        answered: the column that says whether an item was answered.
        c: a column name.
        blank: item numbers with no answer.
        v: one answer.
        g: the gold table.
    """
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
    """Takes:
        Nothing.
    Returns:
        Nothing (the command line options come from sys.argv).
    Purpose:
        Builds the card CSV files for the chosen check, or applies a downloaded sheet's answers.
    Variables:
        ap: the argument parser.
        args: the parsed command line options.
        path: the check file the cards are built from.
        f: the open output file.
        judge_name: file name of the judge check cards.
        name: file name of one cards file.
        rows: the card rows for that file.
    """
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

"""Turns the text of the NYC TOHP interview transcripts into clean speech with speaker turns and character offsets.

This belongs to the notes data expansion (silver notes from transcripts). It removes page headers, joins wrapped lines,
finds who is speaking, and marks each turn as narrator, interviewer or other. Input is the text of each transcript page
and the narrator's name; output is one cleaned text plus a list of turns that point into it by character position.

Names:
    HEADER: matches the running page header line.
    LABEL: matches a speaker label at the start of a line.
    NAME_ONLY: matches a line that holds only a name (a label that wrapped).
    FOLD: maps curly quotes, dashes, ellipses and non-breaking spaces to plain characters.
"""
import re
import unicodedata

from rapidfuzz import fuzz

HEADER = re.compile(r"^\s*NYC\s+TOHP\s+Transcript\b.*\bPage\s+\d+", re.I)
LABEL = re.compile(r"^((?:[A-Z][\w.'’\-]*\s+){0,3}[A-Z][\w.'’\-]*):\s?")
NAME_ONLY = re.compile(r"^[A-Z][\w.'’\-]*$")
FOLD = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "—": "-", "–": "-", "…": "...", "\xa0": " "})


def slug(name):
    """Takes:
        name: a narrator's name.
    Returns:
        A file-name-safe id with only letters, digits and hyphens.
    Purpose:
        Makes a narrator name usable in file names.
    Variables:
        ascii_name: the name with accents removed.
    """
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "-", ascii_name).strip("-")


def cover_interviewer(cover):
    """Takes:
        cover: the text of the transcript cover page.
    Returns:
        The interviewer name from the cover, or an empty string if there is none.
    Purpose:
        Reads the interviewer name from the cover page.
    Variables:
        m: the regex match for the interviewer line.
    """
    m = re.search(r"Interviewers?:\s*(.+)", cover)
    return m.group(1).strip() if m else ""


def _tokens(name):
    """Takes:
        name: a person's name or label.
    Returns:
        A set of lower-case name parts without dots.
    Purpose:
        Splits a name into parts that can be compared.
    Variables:
        t: one part of the name.
    """
    return {t.lower().strip(".") for t in re.split(r"[\s/&,]+", name) if t}


def _names_match(label_tokens, ref):
    """Takes:
        label_tokens: the name parts of a speaker label.
        ref: the name parts of the person to compare with.
    Returns:
        True if every label part matches some reference part, allowing small typos in the archive.
    Purpose:
        Decides whether a speaker label refers to a given person.
    Variables:
        t: a label name part.
        r: a reference name part.
    """
    return bool(label_tokens) and all(any(t == r or fuzz.ratio(t, r) >= 75 for r in ref) for t in label_tokens)


def body_lines(pages):
    """Takes:
        pages: the text of each page; page one is the cover and is skipped.
    Returns:
        A list of body lines without running headers.
    Purpose:
        Collects the spoken lines, and joins a name that wrapped onto its own line to the label line after it.
    Variables:
        lines: all non-header lines of pages two onward.
        out: the lines kept so far.
        ln: one line.
        s: that line without outer spaces.
        page: one page's text.
    """
    lines = [ln.rstrip() for page in pages[1:] for ln in page.splitlines() if not HEADER.match(ln)]
    out = []
    for ln in lines:
        s = ln.strip()
        if out and NAME_ONLY.match(out[-1].strip()) and LABEL.match(s):
            out[-1] = f"{out[-1].strip()} {s}"
        else:
            out.append(ln)
    return out


def parse(pages, narrator):
    """Takes:
        pages: the text of each page; page one is the cover.
        narrator: the narrator's name.
    Returns:
        A pair (clean text, turns). Each turn is a dict with label, role, and the start and end character offsets
        of its spoken text in the clean text.
    Purpose:
        Splits the transcript into speaker turns and decides each turn's role by matching labels to the narrator and
        to the cover's interviewer. If no label matches the interviewer, the most frequent remaining label is taken as
        the interviewer, and any other label is "other".
    Variables:
        interviewer: name parts of the interviewer.
        narrator_tokens: name parts of the narrator.
        lines: the body lines.
        counts: how often each speaker label appears.
        ln: one line.
        m: the label match on a line.
        labels: the speaker labels kept as real turns.
        lab: one speaker label.
        n: how many times a label appears.
        others: labels that match neither person, most frequent first.
        turns: the turns found, with their spoken lines.
        cur: the turn being filled.
        s: a line without outer spaces.
        text: the clean text being built.
        out: the finished turns with offsets.
        t: one turn.
        spoken: the joined spoken text of a turn.
        part: one spoken line of the turn.
        glue: the space, or nothing, put between joined lines.
        prefix: the speaker label text put before the speech.
        start: where the speech begins in the clean text.
    """
    interviewer = _tokens(cover_interviewer(pages[0]))
    narrator_tokens = _tokens(narrator)
    lines = body_lines(pages)
    counts = {}
    for ln in lines:
        m = LABEL.match(ln.strip())
        if m:
            counts[m.group(1)] = counts.get(m.group(1), 0) + 1

    def role(label):
        """Takes:
            label: a speaker label.
        Returns:
            "narrator", "interviewer" or "other".
        Purpose:
            Decides a label's role by matching it with the narrator and interviewer names.
        Variables:
            toks: the name parts of the label.
        """
        toks = _tokens(label)
        if _names_match(toks, narrator_tokens):
            return "narrator"
        if _names_match(toks, interviewer):
            return "interviewer"
        return "other"

    labels = {lab for lab, n in counts.items() if n >= 2 or role(lab) != "other"}
    if not any(role(lab) == "interviewer" for lab in labels):
        # No label matches the cover's interviewer: in a two-person interview the other frequent label asks the questions.
        others = sorted((lab for lab in labels if role(lab) == "other"), key=lambda lab: -counts[lab])
        if others:
            interviewer = _tokens(others[0])
    turns, cur = [], None
    for ln in lines:
        s = ln.strip()
        m = LABEL.match(s)
        if m and m.group(1) in labels:
            cur = dict(label=m.group(1), role=role(m.group(1)), parts=[s[m.end():]])
            turns.append(cur)
        elif cur is not None and s:
            cur["parts"].append(s)
    text, out = "", []
    for t in turns:
        spoken = ""
        for part in t["parts"]:
            if not part:
                continue
            glue = "" if not spoken or spoken.endswith(("-", "—")) else " "
            spoken += glue + part
        spoken = re.sub(r"[ \t]+", " ", spoken).strip()
        prefix = f"{t['label']}: "
        start = len(text) + len(prefix)
        text += prefix + spoken + "\n\n"
        out.append(dict(label=t["label"], role=t["role"], start=start, end=start + len(spoken)))
    return text, out


def fold_with_map(text):
    """Takes:
        text: any text.
    Returns:
        A pair (folded text, list that gives each folded character's position in the original text).
    Purpose:
        Lowers case and unifies quotes, dashes, ellipses and spaces, so texts can be matched loosely and mapped back.
    Variables:
        chars: the folded characters so far.
        index: the original position of each folded character.
        i: position in the original text.
        ch: one original character.
        c: one folded character.
    """
    chars, index = [], []
    for i, ch in enumerate(text):
        for c in ch.translate(FOLD).casefold():
            if c.isspace():
                if chars and chars[-1] == " ":
                    continue
                c = " "
            chars.append(c)
            index.append(i)
    return "".join(chars), index

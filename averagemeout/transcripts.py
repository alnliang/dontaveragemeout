"""NYC TOHP transcript PDFs -> clean text with speaker turns and character offsets (for the data expansion)."""
import re
import unicodedata

from rapidfuzz import fuzz

HEADER = re.compile(r"^\s*NYC\s+TOHP\s+Transcript\b.*\bPage\s+\d+", re.I)
LABEL = re.compile(r"^((?:[A-Z][\w.'’\-]*\s+){0,3}[A-Z][\w.'’\-]*):\s?")
NAME_ONLY = re.compile(r"^[A-Z][\w.'’\-]*$")
FOLD = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "—": "-", "–": "-", "…": "...", "\xa0": " "})


def slug(name):
    """Filename-safe narrator id, e.g. 'B. Hawk Snipes' -> 'B-Hawk-Snipes'."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "-", ascii_name).strip("-")


def cover_interviewer(cover):
    m = re.search(r"Interviewers?:\s*(.+)", cover)
    return m.group(1).strip() if m else ""


def _tokens(name):
    return {t.lower().strip(".") for t in re.split(r"[\s/&,]+", name) if t}


def _names_match(label_tokens, ref):
    """Every label token matches a reference token, tolerating the archive's typos (e.g. Smtih/Smith, Hine/Hines)."""
    return bool(label_tokens) and all(any(t == r or fuzz.ratio(t, r) >= 75 for r in ref) for t in label_tokens)


def body_lines(pages):
    """Lines of pages 2.., without running headers; a name wrapped onto its own line rejoins the next label line."""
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
    """Return (text, turns): turns are dicts with label, role, start, end (offsets of the spoken text in `text`).

    Roles come from the cover's interviewer name and the narrator's name; other frequent labels are 'other'.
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
    """Casefold and unify quotes, dashes, ellipses and whitespace; also return each folded char's original offset."""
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

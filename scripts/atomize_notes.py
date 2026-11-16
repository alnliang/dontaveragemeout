"""Turns the quotes picked for the notes data expansion into one-fact notes, then checks each note against its quote.
This belongs to the notes data expansion (silver notes from transcripts). A model (opus) rewrites each verbatim quote into notes written the way the team writes them (docs/data_expansion.md, section 8; configs/atomize_prompt.yaml), and code keeps a note only if it passes the checks below.
Input is the picks file (outputs/expansion/picks/P6.csv) plus the transcripts; output is outputs/expansion/atomic_notes.csv and a "_failed.csv" file of rejected notes. Model answers are cached like every other model call.
run [--picks P] [--narrators N ...] [--batch]: one request per narrator, with every quote and the conversation around it.
build [--picks P] [--out O]: reads the cached answers and keeps a note only if it only cuts words from the quote (a cut between two kept pieces may not remove a negation; cuts at the start or end of the quote are not checked for negations) and adds [bracketed] words found in the conversation. A quote whose notes all fail is kept whole (atomized = no); a quote with no fact about the narrator is left out.
Names: WIDTH is how many characters of conversation are shown on each side of a quote. NEGATION finds negative words that a cut may not remove. STOP lists small words ignored when checking a bracket. IDENTITY finds words never allowed inside a bracket. TOKEN splits text into words. FILLER_* and the other upper-case sets and patterns drive the filler check (which words count as spoken fillers)."""
import argparse
import functools
import difflib
import re

import pandas as pd
import yaml

from averagemeout import collection as C
from averagemeout import llm
from averagemeout import transcripts as T
from averagemeout.data import OUTPUTS, ROOT, load_config

PROMPT = ROOT / "configs" / "atomize_prompt.yaml"
PICKS = OUTPUTS / "expansion" / "picks" / "P6.csv"
OUT = OUTPUTS / "expansion" / "atomic_notes.csv"
WIDTH = 600  # characters of conversation on each side of a quote
NEGATION = re.compile(r"\b(not|cannot|never|no|nope|nobody|nothing|nowhere|neither|nor|none|without|hardly|barely)\b|n[’']t\b",
                      re.I)
STOP = {"the", "and", "was", "were", "has", "have", "had", "with", "from", "that", "this", "they", "their", "them",
        "about", "into", "for", "but", "who", "what", "when", "where", "which", "been", "being", "are", "her", "his",
        "she", "him", "its", "our", "your", "you", "she's", "he's", "i'm", "my", "me", "at", "in", "on", "of", "to",
        "a", "an", "is", "it", "as", "by", "or", "so", "be", "do", "did", "does", "also", "then", "there", "these",
        "those", "some", "very", "just", "like"}


@functools.cache
def prompt():
    """Takes:
        Nothing.
    Returns:
        A dict, the parsed contents of configs/atomize_prompt.yaml (system text and task template).
    Purpose:
        Loads the prompt file once and keeps it in memory for later calls."""
    return yaml.safe_load(PROMPT.read_text(encoding="utf-8"))


def schema():
    """Takes:
        Nothing.
    Returns:
        A dict, the JSON schema that the model answer must follow: a list of quotes, each with an id and its notes (text and cluster).
    Purpose:
        Describes the shape of the answer so the model returns data the code can read.
    Variables:
        note: schema of one note (text and cluster).
        item: schema of one quote entry (id and its list of notes)."""
    note = {"type": "object", "additionalProperties": False, "required": ["text", "cluster"],
            "properties": {"text": {"type": "string"}, "cluster": {"type": "string", "enum": list(C.CLUSTERS)}}}
    item = {"type": "object", "additionalProperties": False, "required": ["id", "notes"],
            "properties": {"id": {"type": "string"}, "notes": {"type": "array", "items": note}}}
    return {"type": "object", "additionalProperties": False, "required": ["quotes"],
            "properties": {"quotes": {"type": "array", "items": item}}}


def item_id(start, end):
    """Takes:
        start: first character position of the quote in the transcript.
        end: last character position of the quote.
    Returns:
        A string "start-end" that names the quote.
    Purpose:
        Gives each quote a stable id used in the request and in the answer."""
    return f"{int(start)}-{int(end)}"


def request(narrator, picks, model):
    """Takes:
        narrator: name of the narrator whose quotes are sent.
        picks: table of picked quotes (columns narrator, start, end, cluster).
        model: model settings dict put into the request.
    Returns:
        A dict, one request with a cached-answer id, holding every quote of the narrator in transcript order.
    Purpose:
        Builds the single request that asks the model to turn the narrator's quotes into notes.
    Variables:
        p: the prompt dict.
        defs: definitions of each note cluster.
        rows: the narrator's picked quotes sorted by start.
        r: one quote row.
        c: one cluster name.
        quotes: text block with every quote and its surrounding conversation.
        task: the filled task text.
        req: the request before its id is added."""
    p, defs = prompt(), C.prompts()["clusters"]
    rows = picks[picks["narrator"] == narrator].sort_values("start")
    quotes = "\n\n".join(f"id {item_id(r.start, r.end)} (cluster: {r.cluster}):\n{C.passage(narrator, r.start, r.end, WIDTH)}"
                         for r in rows.itertuples())
    task = p["task"].format(clusters="\n".join(f"- {c}: {defs[c]}" for c in C.CLUSTERS), narrator=narrator,
                            quotes=quotes)
    req = dict(pipeline="atomize", narrator=narrator, group="all", sample=0, model=model, system=p["system"],
               transcript="", task=task, schema=schema())
    return dict(req, id=C.request_id(req))


# Never inside a bracket: identity words, and gendered pronouns (a bracket names the person instead).
IDENTITY = re.compile(r"\b(\w*gender\w*|trans\w*|non[\s-]?binary|enby|cis\w*|queer|gay|lesbian|bi|bi-?sexual|"
                      r"pan-?sexual|a-?sexual|aromantic|intersex|two[\s-]?spirit|dyke|butch|femme|masc|wom[ae]n|m[ae]n|"
                      r"girls?|boys?|female|male|feminin\w*|masculin\w*|identif\w*|he|she|him|her|his|hers|himself|"
                      r"herself)\b", re.I)
TOKEN = re.compile(r"[a-z0-9]+(?:['’][a-z]+)?")


def bracket_problem(content, transcript, max_words=4):
    """Takes:
        content: text found inside a bracket.
        transcript: the narrator's whole interview text.
        max_words: longest allowed bracket, in words.
    Returns:
        A string saying why the bracket is not allowed, or None when it is fine.
    Purpose:
        Checks that a bracket is short, has no identity words or gendered pronouns, and uses only words from the interview.
    Variables:
        hay: the interview text in folded (plain, lower-case) form.
        words: the bracket's words, without small stop words.
        w: one such word.
        missing: bracket words not found in the interview."""
    if len(content.split()) > max_words:
        return "longer than four words" if max_words == 4 else f"longer than {max_words} words"
    if IDENTITY.search(content):
        return "identity words or gendered pronouns"
    hay = T.fold_with_map(transcript)[0]
    words = [w for w in TOKEN.findall(T.fold_with_map(content)[0]) if w not in STOP]
    missing = [w for w in words if not re.search(rf"(?<![a-z0-9'’]){re.escape(w)}(?![a-z0-9'’])", hay)]
    return f"not in the interview: {missing}" if missing else None


def check_note(note, quote, context, max_bracket=4):
    """Takes:
        note: the note written by the model.
        quote: the verbatim source quote.
        context: the narrator's whole transcript, where brackets must be found.
        max_bracket: longest allowed bracket, in words.
    Returns:
        None if the note is allowed, else a string saying why it fails.
    Purpose:
        Tells whether the note only cuts words from the quote and adds only short grounded brackets. A cut between two kept pieces may not remove a negation; cuts at the start or end of the quote are not checked for negations."""
    return exact(note, quote, context, max_bracket)[1]


def exact(note, quote, context, max_bracket=4):
    """Takes:
        note: the note written by the model.
        quote: the verbatim source quote.
        context: the narrator's whole transcript, where brackets must be found.
        max_bracket: longest allowed bracket, in words.
    Returns:
        A pair (rebuilt note or None, reason it fails or None). The rebuilt note uses the quote's own characters for every kept piece.
    Purpose:
        Does the real check behind check_note: finds each piece of the note inside the quote, in order, and rejects bad cuts or brackets.
    Variables:
        text: the note without outer spaces and quote marks.
        parts: the note split into plain text, brackets and cut marks.
        p: one piece when testing for unbalanced brackets.
        folded: the quote in folded (plain, lower-case) form.
        index: maps each folded position back to the original quote.
        pos: position in the folded quote where the next piece must start.
        found: True once a piece with real words has matched.
        out: pieces of the rebuilt note.
        part: the piece being checked.
        why: reason a bracket fails.
        chunk: the piece in folded form.
        i: position where the chunk was found in the quote, or -1.
        gap: quote text skipped between two pieces.
        lead: spaces before the piece.
        trail: spaces after the piece."""
    text = note.strip().strip('"“”').strip()
    parts = re.split(r"(\[[^\[\]]*\]|\.\.\.|…)", text)
    if any(("[" in p or "]" in p) and not (p.startswith("[") and p.endswith("]")) for p in parts):
        return None, "unbalanced or nested brackets"
    folded, index = T.fold_with_map(quote)
    pos, found, out = 0, False, []
    for part in parts:
        if not part.strip() or part in ("...", "…"):
            out.append(part)
            continue
        if part.startswith("["):
            why = bracket_problem(part[1:-1], context, max_bracket)
            if why:
                return None, f"bracket {part}: {why}"
            out.append(part)
            continue
        chunk = T.fold_with_map(part)[0].strip(" ,;:")
        if not chunk:
            out.append(part)
            continue
        i = folded.find(chunk, pos)
        while i >= 0 and not C.whole_words(folded, i, i + len(chunk)):
            i = folded.find(chunk, i + 1)
        if i < 0:
            return None, f"not the narrator's words: {part.strip()}"
        gap = folded[pos:i]  # text between chunks is always a marked cut: chunks are split only at marks
        if found and NEGATION.search(gap):
            return None, f"a cut removes a negation: {gap.strip()}"
        lead, trail = part[:len(part) - len(part.lstrip())], part[len(part.rstrip()):]
        out.append(lead + quote[index[i]:index[i + len(chunk) - 1] + 1] + trail)
        pos = i + len(chunk)
        found = found or bool(TOKEN.search(chunk))  # punctuation alone is not a note
    return ("".join(out).strip(), None) if found else (None, "no words from the quote")


FILLER_RUN = re.compile(r"(?:um+|uh+|erm?|ah|like|you know|i mean|i guess|yeah|yep|okay|ok|well|so|and|but)(?: (?:um+|uh+|erm?|ah|like|you know|i mean|i guess|yeah|yep|okay|ok|well|so|and|but))*")
LEADING_ONLY = {"well", "so", "and", "but"}  # a conjunction is a filler only at the start of the note
ALWAYS_VERB = {"not", "look", "looks", "looked", "sound", "sounds", "seem", "seems", "feel", "feels", "something", "anything",
               "nothing", "everything", "exactly", "kind", "sort"}  # "like" after these is a comparison
AUX = {"i", "you", "we", "they", "he", "she", "who", "people", "would", "do", "did", "does", "will", "don't", "didn't"}
FILLER_BEFORE = {"maybe", "just", "really", "actually", "so", "very", "pretty", "totally", "literally", "basically", "probably",
                 "definitely", "kind", "sort", "get", "go", "went", "felt", "feel", "grew", "got", "was", "were", "had", "have",
                 "said", "saw", "see", "know", "knew", "think", "thought", "made", "make", "took", "take", "came", "come",
                 "dress", "present", "do", "did", "would", "could", "can", "will", "all", "also", "still", "never", "always",
                 "sometimes", "often", "only", "even", "now", "then", "there", "here", "in", "on", "at", "for", "when", "if"}  # "I like went": a filler
FILLER_WORDS = {"um", "uh", "er", "erm", "ah", "like", "you", "know", "i", "mean", "guess", "yeah", "yep", "okay", "ok", "well", "so", "and", "but"}
FILLER_ANY = re.compile(r"\b(?:um+|uh+|erm?|ah|like|you know|i mean|i guess|yeah|yep|okay|ok|well|so|and|but)\b")
FILLER_TOKEN = re.compile(r"\[[^\[\]]*\]|\.\.\.|…|[\w]+(?:['’][\w]+)?")
PUNCT_TOKEN = re.compile(r"\[[^\[\]]*\]|\.\.\.|…|[\w]+(?:['’][\w]+)?|[^\w\s]")  # every mark is a token of its own
CUTTABLE = {",", ";", ":", ".", "-", "–", "—", "...", "…", '"', "“", "”", "‘", "’", "'"}  # marks that may go with a cut word


def tokens(text):
    """Takes:
        text: any note text.
    Returns:
        A list of strings: words, brackets, cut marks and single punctuation marks, with curly apostrophes made straight.
    Purpose:
        Splits text into pieces so two notes can be compared piece by piece.
    Variables:
        t: one token."""
    return [t.replace("’", "'") for t in PUNCT_TOKEN.findall(text)]


def is_word(t):
    """Takes:
        t: one token from tokens.
    Returns:
        True if the token is a word or a bracket, False if it is a punctuation mark.
    Purpose:
        Separates real words from marks in the filler and cut checks."""
    return bool(re.match(r"\w", t)) or t.startswith("[")


def punct_cut(a, i1, i2):
    """Takes:
        a: token list of the original note.
        i1: index where the deleted tokens start.
        i2: index just after the deleted tokens.
    Returns:
        A string saying why the cut is not allowed, or None.
    Purpose:
        Rejects a deletion that removes an unusual mark, or a mark between two digits.
    Variables:
        k: index of the token being checked.
        t: that token.
        before: token just before it.
        after: token just after it."""
    for k in range(i1, i2):
        t = a[k]
        if is_word(t):
            continue
        if t not in CUTTABLE:
            return f"a cut removes {t!r}"
        before, after = a[k - 1] if k else "", a[k + 1] if k + 1 < len(a) else ""
        if before[:1].isdigit() and after[:1].isdigit():
            return f"a cut joins digits: {before}{t}{after}"
    return None


def filler_cut(before, after):
    """Takes:
        before: the note text before cleaning.
        after: the note text after the model removed fillers.
    Returns:
        None if only core fillers were cut, else a string saying why not.
    Purpose:
        Allows only these edits: cutting um, uh, filler "like", you know, I mean, I guess, yeah, okay, a repeated word, and a leading and, so, but or well. A "like" used as a verb or comparison, brackets and all other words must stay.
    Variables:
        a: tokens of the text before.
        b: tokens of the text after.
        sm: matcher listing what was kept, deleted or changed.
        op: kind of edit (equal, delete, replace, insert).
        i1: start of the edit in a.
        i2: end of the edit in a.
        j1: start of the edit in b.
        j2: end of the edit in b.
        k: running index into a token list.
        x: token of a at that index.
        y: token of b at that index.
        why: reason a mark cut fails.
        run: lower-case words that were deleted.
        rest: deleted words that are not fillers (only a repeated word may be left).
        n: how many such words.
        words: all words of the text before, lower-case.
        w1: number of words before the deleted run.
        repeat: True if the leftover words repeat a neighbour.
        t: one token.
        fillers: deleted words that are filler words.
        prev: the token before a deleted "like".
        nxt: the token after it."""
    a, b = tokens(before), tokens(after)
    if not any(re.match(r"\w", t) for t in b):
        return "no words left"
    sm = difflib.SequenceMatcher(None, [t.lower() for t in a], [t.lower() for t in b], autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            if any(x != y for k, (x, y) in enumerate(zip(a[i1:i2], b[j1:j2])) if not (j1 + k == 0)):
                return "a kept word changed case"
            continue
        if op != "delete":
            return f"changed or added words: {' '.join(a[i1:i2])} -> {' '.join(b[j1:j2])}"
        why = punct_cut(a, i1, i2)
        if why:
            return why
        run = [t.lower() for t in a[i1:i2] if is_word(t)]
        rest = FILLER_ANY.sub(" ", " ".join(run)).split()  # words that are not fillers: only a repeat may remain
        if rest:
            n = len(rest)
            words = [t.lower() for t in a if is_word(t)]
            w1 = sum(is_word(t) for t in a[:i1])
            repeat = words[max(0, w1 - n):w1] == rest or words[w1 + len(run):w1 + len(run) + n] == rest
            if not repeat or any(t.startswith("[") or t == "..." for t in rest):
                return f"not a filler: {' '.join(run)}"
        fillers = [t for t in run if t in FILLER_WORDS]
        if i1 > 0 and set(fillers) & LEADING_ONLY:
            return f"conjunction cut in the middle: {' '.join(run)}"
        for k in range(i1, i2):
            if a[k].lower() == "like":
                prev = a[k - 1].lower() if k else ""  # a mark before or after means "like" is set off: a filler
                nxt = a[k + 1].lower() if k + 1 < len(a) else ""
                if prev in ALWAYS_VERB:
                    return f"'like' after {prev!r} is a comparison"
                if (prev in AUX or prev.endswith("n't") or prev.endswith("'d") or prev.endswith("'ll")) and not (
                        nxt == "," or nxt.endswith(("ly", "ed", "...")) or (nxt in FILLER_BEFORE and not DO_SUPPORT(prev))):  # else "like" is the verb: "I like cats"
                    return f"'like' after {prev!r} is a verb"
    return None


def DO_SUPPORT(w):
    """Takes:
        w: the word before "like".
    Returns:
        True if the word is a do-support or modal word or a negated or contracted form (do, did, would, don't, I'd and so on).
    Purpose:
        After such a word "like" is the verb ("I don't like rain"), so it is not cut as a filler."""
    return w in {"do", "did", "does", "would", "will", "don't", "didn't"} or w.endswith(("n't", "'d", "'ll"))


def silent_cut(before, after):
    """Takes:
        before: the original note text.
        after: the trimmed note text.
    Returns:
        None if the only change is deleted words, else a string saying why not.
    Purpose:
        Checks a trim the way the team trimmed the hand-picked notes: no changed words, no deleted negation or bracket, and only ordinary marks removed with a cut word. The first word may change case.
    Variables:
        a: tokens of the text before.
        b: tokens of the text after.
        sm: matcher listing what was kept, deleted or changed.
        op: kind of edit (equal, delete, replace, insert).
        i1: start of the edit in a.
        i2: end of the edit in a.
        j1: start of the edit in b.
        j2: end of the edit in b.
        k: running index into a token list.
        x: token of a at that index.
        y: token of b at that index.
        t: one token.
        why: reason a mark cut fails."""
    a, b = tokens(before), tokens(after)
    if not any(re.match(r"\w", t) for t in b):
        return "no words left"
    sm = difflib.SequenceMatcher(None, [t.lower() for t in a], [t.lower() for t in b], autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            if any(x != y for k, (x, y) in enumerate(zip(a[i1:i2], b[j1:j2])) if j1 + k != 0):
                return "a kept word changed case"
        elif op != "delete":
            return f"changed or added words: {' '.join(a[i1:i2])} -> {' '.join(b[j1:j2])}"
        elif NEGATION.search(" ".join(a[i1:i2])):
            return f"a cut removes a negation: {' '.join(a[i1:i2])}"
        elif any(t.startswith("[") for t in a[i1:i2]):
            return "a cut removes a bracket"
        else:
            why = punct_cut(a, i1, i2)
            if why:
                return why
    return None


def build(picks, responses):
    """Takes:
        picks: table of picked quotes.
        responses: list of cached model responses.
    Returns:
        A tuple: the notes table (one row per checked note), a dict of counts for the quotes, and a table of rejected notes.
    Purpose:
        Reads the cached answers, keeps notes that pass the exact check, keeps a quote whole when nothing passes, and skips quotes the model says hold no fact.
    Variables:
        by_id: responses keyed by request id.
        rows: output note rows.
        kept_whole: number of quotes kept as they were.
        no_fact: number of quotes left out for holding no fact.
        failures: rejected notes with the reason.
        model: model settings from configs/expansion.yaml.
        req: the request for one narrator (to find its id).
        answer: the model's quote list for that narrator.
        notes: notes the model gave, keyed by quote id.
        a: one answered quote entry.
        r: one picked quote row.
        base: the quote row as a dict.
        out: notes the model gave for this quote (later, the final table).
        context: the narrator's whole transcript.
        good: notes that passed the check.
        n: one note.
        c: one picks column name.
        text: the rebuilt note text.
        why: reason a note failed."""
    by_id = {r["id"]: r for r in responses}
    rows, kept_whole, no_fact, failures = [], 0, 0, []
    model = dict(load_config("configs/expansion.yaml")["models"]["opus"], alias="opus")
    for narrator in sorted(picks["narrator"].unique()):
        req = request(narrator, picks, model)
        answer = ((by_id.get(req["id"]) or {}).get("parsed") or {}).get("quotes", [])
        notes = {}
        for a in answer:  # an id answered twice keeps every note given for it
            notes.setdefault(a["id"], []).extend(a["notes"])
        for r in picks[picks["narrator"] == narrator].sort_values("start").itertuples():
            base = r._asdict()
            base.pop("Index", None)
            out = notes.get(item_id(r.start, r.end))
            if out is None:  # not answered: keep the quote as it is
                rows.append(dict(base, note=r.quote, note_cluster=r.cluster, atomized="no"))
                kept_whole += 1
                continue
            if not out:
                no_fact += 1
                continue
            context = C.transcript(narrator)[0]  # brackets may name things from anywhere in the interview
            good = []
            for n in out:
                text, why = exact(n["text"], r.quote, context)
                if why:
                    failures.append(dict(narrator=narrator, quote=r.quote, note=n["text"], why=why))
                else:
                    good.append(dict(n, text=text))
            if not good:
                rows.append(dict(base, note=r.quote, note_cluster=r.cluster, atomized="no"))
                kept_whole += 1
            for n in good:
                rows.append(dict(base, note=n["text"], note_cluster=n["cluster"], atomized="yes"))
    out = pd.DataFrame(rows, columns=[c for c in picks.columns] + ["note", "note_cluster", "atomized"])
    out = out.drop_duplicates(["narrator", "note"])
    return out, dict(quotes=len(picks), notes=len(out), kept_whole=kept_whole, no_fact=no_fact,
                     failed_notes=len(failures)), pd.DataFrame(failures)


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing.
    Purpose:
        Command line entry: "run" sends the requests, "build" writes the notes and rejected-notes files and prints counts.
    Variables:
        ap: the argument parser.
        args: the parsed command line options.
        cfg: settings from configs/expansion.yaml.
        picks: table of picked quotes, possibly limited to some narrators.
        model: model settings for opus.
        reqs: one request per narrator.
        n: one narrator name.
        todo: requests with no cached answer yet.
        new: responses just received.
        row: one new response.
        out: the notes table.
        counts: counts of what happened to the quotes.
        failures: table of rejected notes."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["run", "build"])
    ap.add_argument("--picks", default=str(PICKS), help="gated picks (the final set: P6.csv)")
    ap.add_argument("--narrators", nargs="+", help="only these narrators (a pilot)")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    cfg = load_config("configs/expansion.yaml")
    picks = pd.read_csv(args.picks)
    if args.narrators:
        picks = picks[picks["narrator"].isin(args.narrators)]
    if args.action == "run":
        model = dict(cfg["models"]["opus"], alias="opus")
        reqs = [request(n, picks, model) for n in sorted(picks["narrator"].unique())]
        todo = llm.pending(reqs, "opus")
        print(f"{len(reqs)} requests, {len(todo)} to run")
        new = llm.run_api(todo, "opus", args.batch)
        for row in new:
            print(f"  {row['id']} {row['stop_reason']} out={row['usage']['output_tokens']}")
        print(f"estimated cost of this run: ${llm.cost(new, cfg['models']['opus']['usd_per_mtok']):.2f}")
        return
    out, counts, failures = build(picks, llm.load_responses("opus"))
    out.to_csv(args.out, index=False)
    failures.to_csv(str(args.out).replace(".csv", "_failed.csv"), index=False)
    print(f"wrote {args.out}: {counts}")


if __name__ == "__main__":
    main()

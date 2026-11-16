"""Re-audits the silver notes with a model and writes cleaned note files, one file per pass, for the notes data expansion.
Each pass asks a model (opus) to keep, split, fix, move or drop notes against the team's note rules (docs/data_expansion.md, section 8; configs/audit_prompt.yaml): one fact per note, clear alone, a strict-number Age note, facts about the narrator only. Code then checks every change before it is accepted. Later passes (2 to 11) work on the previous pass output and cover duplicates, first person, spoken fillers, identity clusters, character notes, cluster fixes, repeated notes, gender expression, community and career.
Input is outputs/expansion/atomic_notes.csv (or the previous pass file), the transcripts, Katie's pink rows (data/expansion/silver_pink_rows.csv) and the hand-picked gold notes (data/raw/sheet1.csv). Output is audited_notes*.csv and audited_decisions*.csv in outputs/expansion/. Model answers are cached like every other model call.
run [--notes N] [--narrators X ...] [--only-pink] [--batch] [--dry-run]: one request per narrator; --dry-run prints a token estimate and sends nothing.
gold [--batch]: the same audit on the gold notes, to measure how often it would flag a note the team wrote (gold is never changed).
build [--notes N] [--out O]: reads the cached answers and writes the final notes and one decision row per source note.
score [--only-pink]: recall on held-out pink rows and keep rate on gold, from the cached pilot and gold answers.
Names: PROMPT, NOTES, OUT*, DECISIONS* are the prompt file and the input and output paths of each pass. WIDTH is characters of conversation shown on each side of a quote. DECISION and CATEGORY* are the allowed model answers. NUMBER, FILLER_SCREEN, LIST_SCREEN, TWO_NAMES and FIRST_PERSON are patterns that pick notes or test them. MODES maps a pass flag to (clusters read, clusters a move may not enter, prompt number). IDENTITY_CLUSTERS, EXPRESSION, COMMUNITY, CAREER and PASS7_CLUSTERS are cluster name lists. MAX_BRACKET3 and MAX_HOMETOWN are size limits. PINK and GOLD are the reviewer and hand-picked note files. SHOWN_IN_PROMPT and EXAMPLE_NARRATORS mark pink rows used as prompt examples."""
import argparse
import functools
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

from averagemeout import collection as C
from averagemeout import llm
from averagemeout.data import OUTPUTS, ROOT, load_config

sys.path.insert(0, str(Path(__file__).parent))
import atomize_notes as AT  # noqa: E402

PROMPT = ROOT / "configs" / "audit_prompt.yaml"
NOTES = OUTPUTS / "expansion" / "atomic_notes.csv"
OUT = OUTPUTS / "expansion" / "audited_notes.csv"
DECISIONS = OUTPUTS / "expansion" / "audited_decisions.csv"
OUT2 = OUTPUTS / "expansion" / "audited_notes_pass2.csv"
DECISIONS2 = OUTPUTS / "expansion" / "audited_decisions_pass2.csv"
OUT3 = OUTPUTS / "expansion" / "audited_notes_pass3.csv"
DECISIONS3 = OUTPUTS / "expansion" / "audited_decisions_pass3.csv"
OUT4 = OUTPUTS / "expansion" / "audited_notes_pass4.csv"  # pass 4: spoken fillers removed (--fillers)
DECISIONS4 = OUTPUTS / "expansion" / "audited_decisions_pass4.csv"
# Notes that may hold a core filler: the model decides which "like" is a filler; code checks only deletions were made.
FILLER_SCREEN = re.compile(r"\b(?:um+|uh+|erm?|ah|like|you know|i mean|i guess|yeah|yep|okay|ok)\b|^(?:and|so|but|well)\b|"
                           r"\b(\w+)[,]? \1\b", re.I)
OUT5 = OUTPUTS / "expansion" / "audited_notes_pass5.csv"  # pass 5: one note per narrator in the identity clusters (--identity)
DECISIONS5 = OUTPUTS / "expansion" / "audited_decisions_pass5.csv"
IDENTITY_CLUSTERS = ["Race", "Religion", "Sexual Orientation", "Pronouns", "Identity Self-Description"]
OUT6 = OUTPUTS / "expansion" / "audited_notes_pass6.csv"  # pass 6: Personality/Characteristics by character, list notes split (--character)
DECISIONS6 = OUTPUTS / "expansion" / "audited_decisions_pass6.csv"
LIST_SCREEN = re.compile(r"(?:,|;|\band\b|\bor\b)(?=[^,;]*(?:,|;|\band\b|\bor\b))|\b(?:anti|non|pro)-\w+.*\b(?:anti|non|pro)-\w+", re.I)
TWO_NAMES = re.compile(r"\b[A-Z][\w'’.-]*(?: [A-Z][\w'’.-]*)* (?:and|or) (?:[Tt]he )?(?!I\b)[A-Z]")  # "Majestic and The Basement"

MAX_BRACKET3 = 6  # pass 3 may restate a missing subject in full, like "[I'm going back to school]"
# A note is first person when it holds one of these anywhere (brackets included); "we" counts when it includes the narrator.
FIRST_PERSON = re.compile(r"\b(?:i|i['’](?:m|ve|d|ll)|me|my|mine|myself|we|we['’](?:re|ve|d|ll)|us|our|ours|ourselves)\b", re.I)
OUT7 = OUTPUTS / "expansion" / "audited_notes_pass7.csv"  # pass 7: Identity Self-Description by gender, Hometown by origin, Hobbies (--clusters)
DECISIONS7 = OUTPUTS / "expansion" / "audited_decisions_pass7.csv"
OUT8 = OUTPUTS / "expansion" / "audited_notes_pass8.csv"  # pass 8: duplicates inside a narrator and cluster (--dedupe)
DECISIONS8 = OUTPUTS / "expansion" / "audited_decisions_pass8.csv"
OUT9 = OUTPUTS / "expansion" / "audited_notes_pass9.csv"  # pass 9: Gender Expression is what the narrator does or how they present, not a statement of identity (--expression)
DECISIONS9 = OUTPUTS / "expansion" / "audited_decisions_pass9.csv"
EXPRESSION = ["Gender Expression/Social Experiments"]
OUT10 = OUTPUTS / "expansion" / "audited_notes_pass10.csv"  # pass 10: Community is strictly belonging to a group (--community)
DECISIONS10 = OUTPUTS / "expansion" / "audited_decisions_pass10.csv"
COMMUNITY = ["Community"]
OUT11 = OUTPUTS / "expansion" / "audited_notes_pass11.csv"  # pass 11: Career/Work holds one note per field, more only for a switch or a distinct aspect (--career)
DECISIONS11 = OUTPUTS / "expansion" / "audited_decisions_pass11.csv"
CAREER = ["Career/Work"]
# mode -> (clusters read, clusters a move may not go to, prompt number)
MODES = {None: (None, None, 7), "expression": (EXPRESSION, EXPRESSION + ["Age", "Hometown", "Hobbies/Affinities"], 9),
         "community": (COMMUNITY, COMMUNITY + ["Age", "Hometown", "Hobbies/Affinities"], 10),
         "career": (CAREER, CAREER + ["Age", "Hometown", "Hobbies/Affinities"], 11)}
PASS7_CLUSTERS = ["Identity Self-Description", "Hometown", "Hobbies/Affinities"]
MAX_HOMETOWN = 2
PINK = ROOT / "data" / "expansion" / "silver_pink_rows.csv"
GOLD = ROOT / "data" / "raw" / "sheet1.csv"
WIDTH = 400  # characters of conversation on each side of a quote
DECISION = ["keep", "split", "fix", "recluster", "drop"]
CATEGORY = ["none", "multi_fact", "unclear", "age", "other_person", "no_fact"]
CATEGORY2 = CATEGORY + ["duplicate"]  # the second pass may also drop a duplicate
# Pink rows of these narrators are shown to the model as examples (see the prompt); the rest are held out.
# The prompt's examples also show this held-out note, so it is left out of the held-out score.
SHOWN_IN_PROMPT = {("Bernie Wagenblast", "I'm a grandparent."), ("Dean Spade", "[as] a lawyer"),
                   ("Aoife", "Smith [Smith College] where I’m going now")}
EXAMPLE_NARRATORS = {"Bianey Garcia", "Aristilde Kirby", "Anna Keyes", "Brenda Holder", "Carla Roldos",
                     "Bethany Hines", "Cerah Rowley"}
NUMBER = re.compile(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
                    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|"
                    r"ninety|hundred)\b", re.I)


@functools.cache
def prompt():
    """Takes:
        Nothing.
    Returns:
        A dict, the parsed contents of configs/audit_prompt.yaml (system and task texts for each pass).
    Purpose:
        Loads the audit prompt file once and keeps it in memory."""
    return yaml.safe_load(PROMPT.read_text(encoding="utf-8"))


def schema(second=False):  # second: pass 2 or 3 (adds the duplicate category)
    """Takes:
        second: True for passes 2 and 3, which may also answer "duplicate".
    Returns:
        A dict, the JSON schema of the model answer: a list of audit items (id, decision, category, reason, new notes).
    Purpose:
        Describes the answer shape so the code can read the model reply.
    Variables:
        note: schema of one rewritten note (text, cluster, strict_age).
        item: schema of one audit item."""
    note = {"type": "object", "additionalProperties": False, "required": ["text", "cluster", "strict_age"],
            "properties": {"text": {"type": "string"}, "cluster": {"type": "string", "enum": list(C.CLUSTERS)},
                           "strict_age": {"type": "boolean"}}}
    item = {"type": "object", "additionalProperties": False,
            "required": ["id", "decision", "category", "reason", "notes"],
            "properties": {"id": {"type": "string"}, "decision": {"type": "string", "enum": DECISION},
                           "category": {"type": "string", "enum": CATEGORY2 if second else CATEGORY}, "reason": {"type": "string"},
                           "notes": {"type": "array", "items": note}}}
    return {"type": "object", "additionalProperties": False, "required": ["audit"],
            "properties": {"audit": {"type": "array", "items": item}}}


def with_ids(notes):
    """Takes:
        notes: table of atomic notes (columns narrator, start, end).
    Returns:
        A copy of the table with a new nid column, "start-end#k", where k counts the notes of one source quote.
    Purpose:
        Gives every note an id the model can refer to.
    Variables:
        k: running count of notes within one narrator and quote span."""
    notes = notes.copy()
    k = notes.groupby(["narrator", "start", "end"]).cumcount()
    notes["nid"] = notes["start"].astype(int).astype(str) + "-" + notes["end"].astype(int).astype(str) + "#" + k.astype(str)
    return notes


def clusters_text():
    """Takes:
        Nothing.
    Returns:
        A string with one line "- cluster: definition" for every note cluster.
    Purpose:
        Fills the cluster list into the task text.
    Variables:
        defs: cluster definitions from the collection prompts.
        c: one cluster name."""
    defs = C.prompts()["clusters"]
    return "\n".join(f"- {c}: {defs[c]}" for c in C.CLUSTERS)


def pink_keys():
    """Takes:
        Nothing.
    Returns:
        A set of (narrator, note) pairs for Katie's pink rows, with outer quotes removed.
    Purpose:
        Lets code recognise reviewer-flagged rows by narrator and note text.
    Variables:
        pink: table of pink rows."""
    pink = pd.read_csv(PINK)
    return set(zip(pink["narrator"], pink["note"].str.strip().str.strip('"')))


def request(narrator, notes, model, hint=True, second=False, third=False):
    """Takes:
        narrator: narrator whose notes are sent.
        notes: notes table with nid ids.
        model: model settings dict put in the request.
        hint: if True, pink rows are marked as flagged by a reviewer.
        second: True for pass 2.
        third: True for pass 3.
    Returns:
        A dict, one request with a cached-answer id, holding every note of the narrator grouped by source quote.
    Purpose:
        Builds the audit request for one narrator, with each quote shown with its surrounding conversation.
    Variables:
        p: the prompt dict.
        flagged: pink rows to mark, or an empty set.
        rows: the narrator's notes sorted by start and id.
        blocks: text blocks, one per source quote.
        start: quote start position.
        end: quote end position.
        g: the notes of one quote.
        r: one note row.
        lines: the note lines of one quote.
        key: suffix of the prompt keys ("", "2" or "3").
        task: the filled task text.
        req: the request before its id is added."""
    p = prompt()
    flagged = pink_keys() if hint else set()
    rows = notes[notes["narrator"] == narrator].sort_values(["start", "nid"], kind="stable")
    blocks = []
    for (start, end), g in rows.groupby(["start", "end"], sort=True):
        lines = "\n".join(f'  note {r.nid} (cluster: {r.note_cluster}): "{r.note}"'
                          + (" [FLAGGED by a reviewer: split, fix or drop it]" if (narrator, r.note) in flagged else "")
                          for r in g.itertuples())
        blocks.append(f"{C.passage(narrator, int(start), int(end), WIDTH)}\n{lines}")
    key = "3" if third else "2" if second else ""
    task = p["task" + key].format(clusters=clusters_text(), narrator=narrator, items="\n\n".join(blocks))
    req = dict(pipeline="audit" + key, narrator=narrator, group="all", sample=0, model=model,
               system=p["system" + key],
               transcript="", task=task, schema=schema(second or third))
    return dict(req, id=C.request_id(req))


def gold_notes():
    """Takes:
        Nothing.
    Returns:
        A table of the hand-picked notes with columns narrator, note_cluster, note and nid ("g<row>").
    Purpose:
        Loads the gold notes in the same shape as the silver notes so they can be audited.
    Variables:
        g: the gold table.
        i: row number."""
    g = pd.read_csv(GOLD)
    g = g.rename(columns={"speaker_name": "narrator", "cluster": "note_cluster", "note_text": "note"})
    g["note"] = g["note"].str.strip().str.strip('"')
    g["nid"] = ["g" + str(i) for i in range(len(g))]
    return g


def gold_request(narrator, gold, model):
    """Takes:
        narrator: narrator whose gold notes are sent.
        gold: table from gold_notes.
        model: model settings dict put in the request.
    Returns:
        A dict, one request with a cached-answer id, holding the narrator's gold notes without any conversation.
    Purpose:
        Builds the request that audits gold notes one by one, without context.
    Variables:
        p: the prompt dict.
        rows: the narrator's gold notes.
        r: one note row.
        items: the note lines.
        task: the filled task text.
        req: the request before its id is added."""
    p = prompt()
    rows = gold[gold["narrator"] == narrator]
    items = "\n".join(f'note {r.nid} (cluster: {r.note_cluster}): "{r.note}"' for r in rows.itertuples())
    task = p["gold_task"].format(clusters=clusters_text(), narrator=narrator, items=items)
    req = dict(pipeline="audit_gold", narrator=narrator, group="all", sample=0, model=model, system=p["system"],
               transcript="", task=task, schema=schema())
    return dict(req, id=C.request_id(req))


def answers(narrator, req, by_id):
    """Takes:
        narrator: narrator name (not used in the body).
        req: the request dict, used for its id.
        by_id: cached responses keyed by request id.
    Returns:
        A dict from note id to the model's answer item; empty when the request has no response.
    Purpose:
        Reads the cached reply for a request; if an id is answered twice the first answer is kept.
    Variables:
        out: the answers found.
        a: one answer item."""
    out = {}
    for a in ((by_id.get(req["id"]) or {}).get("parsed") or {}).get("audit", []):
        out.setdefault(a["id"], a)
    return out


def decide(r, a, context, quote, pink=False, max_bracket=4):
    """Takes:
        r: the source note row.
        a: the model's answer item for it.
        context: the narrator's whole transcript.
        quote: the verbatim source quote.
        pink: True if the note is a pink (reviewer-flagged) row.
        max_bracket: longest allowed bracket, in words.
    Returns:
        A pair: the list of final notes for this source note, and the list of checks that failed.
    Purpose:
        Applies the model decision. A pink row never survives unchanged: keep, recluster or a fix that leaves the text as it was becomes a drop.
    Variables:
        out: final notes from _decide.
        failed: failure messages.
        n: one final note."""
    if pink and a["decision"] in ("keep", "recluster"):
        return [], []
    out, failed = _decide(r, a, context, quote, max_bracket)
    if pink:
        out = [n for n in out if n["note"] != r.note]
    return out, failed


def _decide(r, a, context, quote, max_bracket=4):
    """Takes:
        r: the source note row.
        a: the model's answer item for it.
        context: the narrator's whole transcript.
        quote: the verbatim source quote.
        max_bracket: longest allowed bracket, in words.
    Returns:
        A pair: the list of final notes, and the list of failure messages.
    Purpose:
        Keeps the note, drops it, or accepts rewritten notes only if they pass atomize_notes.exact. Only an Age note is moved by recluster.
    Variables:
        good: rewritten notes that passed.
        failed: failure messages for rewritten notes that did not.
        n: one rewritten note.
        text: the rebuilt note text.
        why: reason the note failed, or None."""
    if a["decision"] == "keep" or (a["decision"] == "recluster" and r.note_cluster != "Age"):  # only Age is moved
        return [dict(note=r.note, note_cluster=r.note_cluster, strict_age=r.note_cluster == "Age")], []
    if a["decision"] == "drop":
        return [], []
    good, failed = [], []
    for n in a["notes"]:
        text, why = AT.exact(n["text"], quote, context, max_bracket)
        if why:
            failed.append(f"{n['text']}: {why}")
        else:
            good.append(dict(note=text, note_cluster=n["cluster"], strict_age=n["strict_age"]))
    return good, failed


def one_age_note(df):
    """Takes:
        df: notes table with note_cluster, narrator and strict_age columns.
    Returns:
        A pair: the table without the strict_age column, and the number of Age notes dropped.
    Purpose:
        Keeps at most one Age note per narrator: the earliest one marked strict_age that holds a number. Other Age notes are dropped.
    Variables:
        is_age: True for rows in the Age cluster.
        ok: Age rows that qualify (strict_age and a number).
        keep: qualifying rows that are the first of their narrator.
        gone: Age rows to drop.
        s: running flags of one narrator's qualifying rows."""
    df = df.copy()
    is_age = df["note_cluster"] == "Age"
    ok = is_age & df["strict_age"] & df["note"].str.contains(NUMBER)
    keep = ok & ~ok.groupby(df["narrator"]).transform(lambda s: s.cumsum() > 1)
    gone = is_age & ~keep
    return df[~gone].drop(columns="strict_age"), int(gone.sum())


def words(note):
    """Takes:
        note: a note text.
    Returns:
        A list of lower-case word tokens, with bracket words kept and "..." cuts left out.
    Purpose:
        Splits a note into words for the overlap check."""
    return re.findall(r"[\w']+", note.replace("...", " ").lower())


def drop_overlaps(df):
    """Takes:
        df: notes table with narrator and note columns.
    Returns:
        A pair: the table without overlapped notes, and how many were dropped.
    Purpose:
        Within a narrator, drops a note of 3 or more words that appears as a run of words inside another note, since the longer note says more. Of two notes with the same words the earlier is kept.
    Variables:
        toks: word list of every note.
        n: one note text.
        gone: flags of rows to drop (a list, then a Series).
        i: position of the note being tested.
        narr: narrator of that note.
        t: words of that note.
        hit: True if another note holds it.
        j: position of the other note.
        u: words of the other note.
        k: start offset inside the other note."""
    toks = [words(n) for n in df["note"]]
    gone = []
    for i, (narr, t) in enumerate(zip(df["narrator"], toks)):
        hit = False
        if len(t) >= 3:
            for j in df.index[df["narrator"] == narr]:
                j = df.index.get_loc(j)
                u = toks[j]
                if j != i and len(u) >= len(t) and (len(u) > len(t) or j < i) and any(
                        u[k:k + len(t)] == t for k in range(len(u) - len(t) + 1)):
                    hit = True
                    break
        gone.append(hit)
    gone = pd.Series(gone, index=df.index, dtype=bool)
    return df[~gone], int(gone.sum())


def build(notes, responses, hint=True, second=False, third=False):
    """Takes:
        notes: notes table with nid ids.
        responses: list of cached model responses.
        hint: whether pink rows were marked in the request (must match the run).
        second: True for pass 2.
        third: True for pass 3.
    Returns:
        A tuple: the final notes, a table with one decision row per source note, and a dict of counts.
    Purpose:
        Applies the cached answers, checks every change, then removes extra Age notes, overlaps, non first-person notes (pass 3) and surviving pink rows.
    Errors:
        AssertionError if a pink row survives unchanged; this stops the run.
    Variables:
        by_id: responses keyed by request id.
        model: model settings for opus.
        final: final note rows.
        log: decision rows.
        unanswered: count of notes with no answer.
        skipped_ok: count of skipped notes of answered requests in pass 3.
        pink: set of pink (narrator, note) pairs.
        narrator: the narrator being handled.
        req: that narrator's request.
        ans: answers by note id.
        context: the narrator's whole transcript.
        r: one source note row.
        a: the answer for it.
        base: the columns shared by its log row.
        row: the source note as a dict.
        is_pink: True if it is a pink row.
        out: final notes from decide (later, the whole output table).
        failed: failure messages.
        category: the audit category, or "pink_flagged".
        n: one final note.
        age_dropped: Age notes dropped.
        overlap_dropped: overlapped notes dropped.
        floor_dropped: notes dropped for not being first person.
        first: flags of first-person notes.
        back: flags of rows that became a pink row again.
        k: a (narrator, note) pair.
        v: a count in the decision counts.
        left: pink rows that survived.
        decisions: the decision table."""
    by_id = {r["id"]: r for r in responses}
    model = dict(load_config("configs/expansion.yaml")["models"]["opus"], alias="opus")
    final, log, unanswered, skipped_ok = [], [], 0, 0
    pink = pink_keys()
    for narrator in sorted(notes["narrator"].unique()):
        req = request(narrator, notes, model, hint, second, third)
        ans = answers(narrator, req, by_id)
        context = C.transcript(narrator)[0]
        for r in notes[notes["narrator"] == narrator].sort_values("start", kind="stable").itertuples():
            a = ans.get(r.nid)
            base = dict(narrator=narrator, nid=r.nid, start=r.start, end=r.end, note=r.note, cluster=r.note_cluster)
            if a is None:
                unanswered += 1
                log.append(dict(base, decision="unanswered", category="", reason="", outcome=0, failed=""))
                skipped_ok += third and bool(ans)
                if third and ans:  # pass 3: a note the model skipped (the narrator's request was answered) stays as it is (the first-person floor still applies)
                    row = r._asdict()
                    row.pop("Index", None)
                    final.append(dict(row, audit="unanswered", audit_category="", audit_reason="", strict_age=r.note_cluster == "Age"))
                continue
            is_pink = (narrator, r.note) in pink
            out, failed = decide(r, a, context, r.quote, is_pink, MAX_BRACKET3 if third else 4)
            category = a["category"]
            if is_pink and not out and a["decision"] in ("keep", "recluster", "split", "fix"):
                category = "pink_flagged"
            log.append(dict(base, decision=a["decision"], category=category, reason=a["reason"],
                            outcome=len(out), failed=" | ".join(failed)))
            for n in out:
                row = r._asdict()
                row.pop("Index", None)
                final.append(dict(row, note=n["note"], note_cluster=n["note_cluster"], strict_age=n["strict_age"],
                                  audit=a["decision"], audit_category=category, audit_reason=a["reason"]))
    out = pd.DataFrame(final)
    if out.empty:
        return out, pd.DataFrame(log), dict(unanswered=unanswered, skipped_ok=skipped_ok, floor_dropped=0)
    out, age_dropped = one_age_note(out)
    out, overlap_dropped = drop_overlaps(out)
    floor_dropped = 0
    if third:  # code floor: every note must be first person, whatever the model answered
        first = out["note"].map(lambda n: bool(FIRST_PERSON.search(n)))
        floor_dropped = int((~first).sum())
        out = out[first]
    if second or third:  # a pass-2/3 fix that removes a bracket can restore a pink row's original text: drop it, as in pass 1
        back = pd.Series([k in pink for k in zip(out["narrator"], out["note"])], index=out.index, dtype=bool)
        out = out[~back]
    left = [k for k in zip(out["narrator"], out["note"]) if k in pink]
    assert not left, f"pink rows survived unchanged: {left}"
    out = out.drop(columns="nid").drop_duplicates(["narrator", "note"]).reset_index(drop=True)
    decisions = pd.DataFrame(log)
    return out, decisions, dict(source_notes=len(notes), final_notes=len(out), unanswered=unanswered,
                                age_dropped=age_dropped, overlap_dropped=overlap_dropped, floor_dropped=floor_dropped, skipped_ok=skipped_ok, **{k: v for k, v in decisions["decision"].value_counts().to_dict().items() if k != "unanswered"})


def filler_request(narrator, notes, model):
    """Takes:
        narrator: narrator whose screened notes are sent.
        notes: screened notes table with nid ids.
        model: model settings dict put in the request.
    Returns:
        A dict, one request with a cached-answer id, holding the narrator's screened notes, each with its source quote.
    Purpose:
        Builds the pass 4 request that asks the model to remove spoken fillers.
    Variables:
        p: the prompt dict.
        rows: the narrator's notes sorted by start and id.
        items: the note lines.
        r: one note row.
        req: the request before its id is added."""
    p = prompt()
    rows = notes[notes["narrator"] == narrator].sort_values(["start", "nid"], kind="stable")
    items = "\n".join(f'  note {r.nid}: "{r.note}"   (quote: "{r.quote}")' for r in rows.itertuples())
    req = dict(pipeline="audit4", narrator=narrator, group="all", sample=0, model=model, system=p["system4"],
               transcript="", task=p["task4"].format(narrator=narrator, items=items),
               schema={"type": "object", "additionalProperties": False, "required": ["notes"], "properties": {
                   "notes": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                                        "required": ["id", "text"],
                                                        "properties": {"id": {"type": "string"}, "text": {"type": "string"}}}}}})
    return dict(req, id=C.request_id(req))


def screened(notes):
    """Takes:
        notes: notes table.
    Returns:
        The rows whose note matches FILLER_SCREEN.
    Purpose:
        Picks the notes that may hold a filler word.
    Variables:
        n: one note text."""
    return notes[[bool(FILLER_SCREEN.search(n)) for n in notes["note"]]]


def build_fillers(notes, responses):
    """Takes:
        notes: notes table with nid ids (pass 3 output).
        responses: list of cached model responses.
    Returns:
        A tuple: all notes with fillers removed where allowed, a table with one row per screened note, and a dict of counts.
    Purpose:
        Applies the cleaned texts the model gave. The old text stays in note_before_fillers, and a cleaned note that fails the filler check, loses its first person or becomes a pink row keeps its old text.
    Variables:
        by_id: responses keyed by request id.
        model: model settings for opus.
        pink: set of pink (narrator, note) pairs.
        out: output table (copy of notes, later the final table).
        log: decision rows.
        changed: count of notes changed.
        unanswered: count of notes with no answer.
        narrator: the narrator being handled.
        req: that narrator's request.
        ans: cleaned text by note id.
        a: one answered item.
        r: one screened note row.
        new: the cleaned text.
        why: reason a change is refused.
        outcome: same, changed, failed or unanswered.
        before: row count before removing duplicates.
        overlap_dropped: overlapped notes dropped.
        decisions: the decision table."""
    by_id = {r["id"]: r for r in responses}
    model = dict(load_config("configs/expansion.yaml")["models"]["opus"], alias="opus")
    pink, out, log, changed, unanswered = pink_keys(), notes.copy(), [], 0, 0
    out["note_before_fillers"] = out["note"]
    for narrator in sorted(screened(notes)["narrator"].unique()):
        req = filler_request(narrator, screened(notes), model)
        ans = {}
        for a in ((by_id.get(req["id"]) or {}).get("parsed") or {}).get("notes", []):
            ans.setdefault(a["id"], a["text"])
        for r in screened(notes)[screened(notes)["narrator"] == narrator].itertuples():
            new, why = ans.get(r.nid), ""
            if new is None:
                unanswered += 1
                log.append(dict(narrator=narrator, nid=r.nid, before=r.note, after="", outcome="unanswered", why=""))
                continue
            new = new.strip().strip('"“”').strip()
            if new == r.note:
                outcome = "same"
            else:
                why = AT.filler_cut(r.note, new) or (
                    "lost its first person" if FIRST_PERSON.search(r.note) and not FIRST_PERSON.search(new) else "") or (
                    "became a pink row" if (narrator, new) in pink else "")
                outcome = "failed" if why else "changed"
                if not why:
                    out.loc[r.Index, "note"] = new
                    changed += 1
            log.append(dict(narrator=narrator, nid=r.nid, before=r.note, after=new, outcome=outcome, why=why))
    out = out.drop(columns="nid")
    before = len(out)
    out = out.drop_duplicates(["narrator", "note"]).reset_index(drop=True)
    out, overlap_dropped = drop_overlaps(out)
    decisions = pd.DataFrame(log)
    return out.reset_index(drop=True), decisions, dict(
        screened=len(decisions), changed=changed, unanswered=unanswered, duplicates_dropped=before - len(out) - overlap_dropped,
        overlap_dropped=overlap_dropped, failed=int((decisions["outcome"] == "failed").sum()) if len(decisions) else 0)


def identity_notes(notes):
    """Takes:
        notes: notes table.
    Returns:
        The rows in the identity clusters (IDENTITY_CLUSTERS).
    Purpose:
        Selects the notes read by pass 5."""
    return notes[notes["note_cluster"].isin(IDENTITY_CLUSTERS)]


def identity_request(narrator, notes, model):
    """Takes:
        narrator: narrator whose identity notes are sent.
        notes: notes table with nid ids.
        model: model settings dict put in the request.
    Returns:
        A dict, one request with a cached-answer id, holding the narrator's identity-cluster notes grouped by source quote.
    Purpose:
        Builds the pass 5 request: keep one note per identity value, trim, move or drop.
    Variables:
        p: the prompt dict.
        rows: the narrator's identity notes.
        blocks: text blocks, one per source quote.
        start: quote start position.
        end: quote end position.
        g: the notes of one quote.
        r: one note row.
        lines: the note lines of one quote.
        others: definitions of the clusters a note may move to.
        c: one cluster name.
        item: schema of one audit item.
        req: the request before its id is added."""
    p = prompt()
    rows = identity_notes(notes[notes["narrator"] == narrator]).sort_values(["start", "nid"], kind="stable")
    blocks = []
    for (start, end), g in rows.groupby(["start", "end"], sort=True):
        lines = "\n".join(f'  note {r.nid} (cluster: {r.note_cluster}): "{r.note}"' for r in g.itertuples())
        blocks.append(f"{C.passage(narrator, int(start), int(end), WIDTH)}\n{lines}")
    others = "\n".join(f"- {c}: {C.prompts()['clusters'][c]}" for c in C.CLUSTERS if c not in IDENTITY_CLUSTERS)
    item = {"type": "object", "additionalProperties": False, "required": ["id", "decision", "value", "text", "cluster", "reason"],
            "properties": {"id": {"type": "string"}, "decision": {"type": "string", "enum": ["keep", "move", "drop"]},
                           "value": {"type": "string"}, "text": {"type": "string"},
                           "cluster": {"type": "string"}, "reason": {"type": "string"}}}
    req = dict(pipeline="audit5", narrator=narrator, group="all", sample=0, model=model, system=p["system5"],
               transcript="", task=p["task5"].format(clusters=others, narrator=narrator, items="\n\n".join(blocks)),
               schema={"type": "object", "additionalProperties": False, "required": ["audit"],
                       "properties": {"audit": {"type": "array", "items": item}}})
    return dict(req, id=C.request_id(req))


def build_identity(notes, responses):
    """Takes:
        notes: notes table with nid ids (pass 4 output).
        responses: list of cached model responses.
    Returns:
        A tuple: the final notes, a table with one row per identity note and its decision, and a dict of counts.
    Purpose:
        Keeps one note per narrator, cluster and value. A trim must pass atomize_notes.silent_cut and keep the first person, else the note stays untrimmed. A move must go to a cluster outside the identity clusters and Age, else the note is dropped. Other clusters pass through.
    Variables:
        by_id: responses keyed by request id.
        model: model settings for opus.
        pink: set of pink (narrator, note) pairs.
        out: output table (copy of notes, later the final table).
        log: decision rows.
        drop_idx: row labels to drop.
        unanswered: count of notes with no answer.
        trimmed: count of notes trimmed.
        moved: count of notes moved.
        trim_failed: count of refused trims.
        narrator: the narrator being handled.
        req: that narrator's request.
        ans: answers by note id.
        a: one answer item.
        seen: (cluster, value) pairs already kept.
        r: one note row.
        after: the note text after the decision.
        why: reason text for the log.
        d: the decision (may change to drop).
        key: (cluster, value) of the note.
        new: the trimmed text from the model.
        bad: reason a trim is refused.
        before: row count before removing duplicates.
        overlap_dropped: overlapped notes dropped.
        back: flags of rows that became a pink row.
        k: a (narrator, note) pair.
        decisions: the decision table."""
    by_id = {r["id"]: r for r in responses}
    model = dict(load_config("configs/expansion.yaml")["models"]["opus"], alias="opus")
    pink = pink_keys()
    out = notes.copy()
    out["note_before_trim"] = out["note"]
    log, drop_idx, unanswered, trimmed, moved, trim_failed = [], [], 0, 0, 0, 0
    for narrator in sorted(identity_notes(notes)["narrator"].unique()):
        req = identity_request(narrator, notes, model)
        ans = {}
        for a in ((by_id.get(req["id"]) or {}).get("parsed") or {}).get("audit", []):
            ans.setdefault(a["id"], a)
        seen = set()
        for r in identity_notes(notes[notes["narrator"] == narrator]).sort_values("start", kind="stable").itertuples():
            a = ans.get(r.nid)
            if a is None:
                unanswered += 1
                log.append(dict(narrator=narrator, nid=r.nid, cluster=r.note_cluster, before=r.note, decision="unanswered",
                                value="", after="", why=""))
                continue
            after, why, d = r.note, "", a["decision"]
            if d == "keep":
                key = (r.note_cluster, a["value"].strip().lower())
                if key in seen:
                    d, why = "drop", "same value as an earlier kept note"
                else:
                    seen.add(key)
                    new = a["text"].strip().strip('"“”').strip()
                    if new != r.note:
                        bad = AT.silent_cut(r.note, new) or ("lost its first person" if not FIRST_PERSON.search(new) else "") or (
                            "became a pink row" if (narrator, new) in pink else "")
                        if bad:
                            trim_failed += 1
                            why = f"trim refused: {bad}"
                        else:
                            after = new
                            trimmed += 1
                    out.loc[r.Index, "note"] = after
            elif d == "move":
                if a["cluster"] in C.CLUSTERS and a["cluster"] not in IDENTITY_CLUSTERS and a["cluster"] != "Age":
                    out.loc[r.Index, "note_cluster"] = a["cluster"]
                    moved += 1
                    why = f"moved to {a['cluster']}"
                else:
                    d, why = "drop", f"invalid move target {a['cluster']!r}"
            else:
                why = a["reason"]
            if d == "drop":
                drop_idx.append(r.Index)
            log.append(dict(narrator=narrator, nid=r.nid, cluster=r.note_cluster, before=r.note, decision=d, value=a["value"],
                            after=after, why=why))
    out = out.drop(index=drop_idx).drop(columns="nid")
    before = len(out)
    out = out.drop_duplicates(["narrator", "note"]).reset_index(drop=True)
    out, overlap_dropped = drop_overlaps(out)
    back = pd.Series([k in pink for k in zip(out["narrator"], out["note"])], index=out.index, dtype=bool)
    out = out[~back].reset_index(drop=True)
    decisions = pd.DataFrame(log)
    return out, decisions, dict(unanswered=unanswered, trimmed=trimmed, trim_refused=trim_failed, moved=moved,
                                dropped=len(drop_idx), duplicates_dropped=before - len(out) - overlap_dropped - int(back.sum()),
                                overlap_dropped=overlap_dropped, final_notes=len(out))


def character_notes(notes):
    """Takes:
        notes: notes table.
    Returns:
        The rows pass 6 reads: all Personality/Characteristics notes, plus list-shaped notes of other clusters (not Age or identity).
    Purpose:
        Selects the notes that may need splitting or moving.
    Variables:
        shaped: flags of notes that look like lists or two names.
        n: one note text."""
    shaped = notes["note"].map(lambda n: bool(LIST_SCREEN.search(n) or TWO_NAMES.search(n))) & ~notes["note_cluster"].isin(["Age"] + IDENTITY_CLUSTERS)
    return notes[(notes["note_cluster"] == "Personality/Characteristics") | shaped]


def character_request(narrator, notes, model):
    """Takes:
        narrator: narrator whose notes are sent.
        notes: notes table with nid ids.
        model: model settings dict put in the request.
    Returns:
        A dict, one request with a cached-answer id, holding the narrator's notes selected by character_notes, grouped by source quote.
    Purpose:
        Builds the pass 6 request: keep, split a list into one note per item, move or drop.
    Variables:
        p: the prompt dict.
        rows: the narrator's selected notes.
        blocks: text blocks, one per source quote.
        start: quote start position.
        end: quote end position.
        g: the notes of one quote.
        r: one note row.
        lines: the note lines of one quote.
        part: schema of one split part.
        item: schema of one audit item.
        req: the request before its id is added."""
    p = prompt()
    rows = character_notes(notes[notes["narrator"] == narrator]).sort_values(["start", "nid"], kind="stable")
    blocks = []
    for (start, end), g in rows.groupby(["start", "end"], sort=True):
        lines = "\n".join(f'  note {r.nid} (cluster: {r.note_cluster}): "{r.note}"' for r in g.itertuples())
        blocks.append(f"{C.passage(narrator, int(start), int(end), WIDTH)}\n{lines}")
    part = {"type": "object", "additionalProperties": False, "required": ["text", "cluster"],
            "properties": {"text": {"type": "string"}, "cluster": {"type": "string", "enum": list(C.CLUSTERS)}}}
    item = {"type": "object", "additionalProperties": False, "required": ["id", "decision", "cluster", "reason", "notes"],
            "properties": {"id": {"type": "string"}, "decision": {"type": "string", "enum": ["keep", "split", "move", "drop"]},
                           "cluster": {"type": "string"}, "reason": {"type": "string"},
                           "notes": {"type": "array", "items": part}}}
    req = dict(pipeline="audit6", narrator=narrator, group="all", sample=0, model=model, system=p["system6"],
               transcript="", task=p["task6"].format(clusters=clusters_text(), narrator=narrator, items="\n\n".join(blocks)),
               schema={"type": "object", "additionalProperties": False, "required": ["audit"],
                       "properties": {"audit": {"type": "array", "items": item}}})
    return dict(req, id=C.request_id(req))


def build_character(notes, responses):
    """Takes:
        notes: notes table with nid ids (pass 5 output).
        responses: list of cached model responses.
    Returns:
        A tuple: the final notes, a table with one row per note read and its decision, and a dict of counts.
    Purpose:
        A split part must pass atomize_notes.exact, stay first person and not become a pink row, else the note stays whole. A move to Personality/Characteristics or Age is refused and the note stays. A move into an identity cluster drops a Personality/Characteristics note and keeps a note from any other cluster.
    Variables:
        by_id: responses keyed by request id.
        model: model settings for opus.
        pink: set of pink (narrator, note) pairs.
        rows: final note rows.
        log: decision rows.
        unanswered: number of notes read whose narrator's request has no answer yet.
        split_failed: count of refused splits.
        read: row labels of the notes pass 6 reads.
        ans: answers per narrator.
        n: one narrator name.
        r: one note row.
        base: the note as a dict.
        a: the answer for the note.
        d: the decision (may change to keep or drop).
        why: reason text for the log.
        parts: accepted split parts as (text, cluster).
        text: text of one split part.
        bad: reason a split part is refused.
        cluster: cluster of one split part.
        t: part text, when joining the log.
        _: unused second item of a part.
        out: the final notes table.
        overlap_dropped: overlapped notes dropped.
        back: flags of rows that became a pink row.
        k: a (narrator, note) pair.
        v: a count in the decision counts.
        c: one column name of the notes table.
        decisions: the decision table."""
    by_id = {r["id"]: r for r in responses}
    model = dict(load_config("configs/expansion.yaml")["models"]["opus"], alias="opus")
    pink = pink_keys()
    rows, log, unanswered, split_failed = [], [], 0, 0
    read = set(character_notes(notes).index)
    ans = {n: answers(n, character_request(n, notes, model), by_id) for n in character_notes(notes)["narrator"].unique()}
    for r in notes.itertuples():
        base = {k: v for k, v in r._asdict().items() if k != "Index"}
        if r.Index not in read:
            rows.append(base)
            continue
        a = ans[r.narrator].get(r.nid)
        if a is None:
            unanswered += not ans[r.narrator]  # a skipped note of an answered request stays as it is
            log.append(dict(narrator=r.narrator, nid=r.nid, cluster=r.note_cluster, before=r.note, decision="skipped", after="", why="model skipped it; kept"))
            rows.append(base)
            continue
        d, why, parts = a["decision"], a["reason"], []
        if d == "split":
            for n in a["notes"]:
                text, bad = AT.exact(n["text"], r.quote, C.transcript(r.narrator)[0], MAX_BRACKET3)
                bad = bad or ("not first person" if not FIRST_PERSON.search(text) else "") or (
                    "a pink row" if (r.narrator, text) in pink else "") or (
                    "cluster Age or identity" if n["cluster"] == "Age" or n["cluster"] in IDENTITY_CLUSTERS else "")
                if bad:
                    split_failed += 1
                    why = f"split refused ({n['text']}: {bad}); kept whole"
                    parts = []
                    break
                parts.append((text, n["cluster"]))
            if not parts:
                d = "keep"
        if d == "move" and a["cluster"] in IDENTITY_CLUSTERS:  # pass 5 fixed those clusters: never refill them
            d, why = ("drop", "a raw characteristic; identity clusters are not refilled") if r.note_cluster == "Personality/Characteristics" else ("keep", "move into an identity cluster refused; kept")
            if d == "keep":
                rows.append(base)
        elif d == "move" and (a["cluster"] in C.CLUSTERS and a["cluster"] not in ("Personality/Characteristics", "Age")):
            rows.append(dict(base, note_cluster=a["cluster"]))
            why = f"moved to {a['cluster']}"
        elif d == "move":
            d, why = "keep", f"invalid move target {a['cluster']!r}; kept"
            rows.append(base)
        elif d == "split":
            for text, cluster in parts:
                rows.append(dict(base, note=text, note_cluster=cluster, note_before_fillers=text, note_before_trim=text))
        elif d == "keep":
            rows.append(base)
        log.append(dict(narrator=r.narrator, nid=r.nid, cluster=r.note_cluster, before=r.note, decision=d,
                        after=" || ".join(t for t, _ in parts), why=why))
    out = pd.DataFrame(rows, columns=[c for c in notes.columns if c != "nid"])
    out = out.drop_duplicates(["narrator", "note"]).reset_index(drop=True)
    out, overlap_dropped = drop_overlaps(out)
    back = pd.Series([k in pink for k in zip(out["narrator"], out["note"])], index=out.index, dtype=bool)
    out = out[~back].reset_index(drop=True)
    decisions = pd.DataFrame(log)
    return out, decisions, dict(unanswered=unanswered, split_refused=split_failed, overlap_dropped=overlap_dropped,
                                **{k: v for k, v in decisions["decision"].value_counts().to_dict().items() if k != "unanswered"}, final_notes=len(out))


def cluster_notes(notes, clusters=PASS7_CLUSTERS):
    """Takes:
        notes: notes table.
        clusters: cluster names to select.
    Returns:
        The rows whose cluster is in the list (default PASS7_CLUSTERS).
    Purpose:
        Selects the notes read by pass 7 and the later cluster passes."""
    return notes[notes["note_cluster"].isin(clusters)]


def expression_notes(notes):
    """Takes:
        notes: notes table.
    Returns:
        The Gender Expression/Social Experiments rows.
    Purpose:
        Selects the notes read by pass 9."""
    return cluster_notes(notes, EXPRESSION)


def community_notes(notes):
    """Takes:
        notes: notes table.
    Returns:
        The Community rows.
    Purpose:
        Selects the notes read by pass 10."""
    return cluster_notes(notes, COMMUNITY)


def cluster_request(narrator, notes, model, expr=None):
    """Takes:
        narrator: narrator whose notes are sent.
        notes: notes table with nid ids.
        model: model settings dict put in the request.
        expr: pass mode key in MODES (None for pass 7, or "expression", "community", "career").
    Returns:
        A dict, one request with a cached-answer id, holding the narrator's notes in the clusters that pass reads, grouped by source quote.
    Purpose:
        Builds the request for passes 7, 9, 10 and 11: keep, move to another cluster, or drop.
    Variables:
        p: the prompt dict.
        rows: the narrator's notes in the clusters read.
        blocks: text blocks, one per source quote.
        start: quote start position.
        end: quote end position.
        g: the notes of one quote.
        r: one note row.
        lines: the note lines of one quote.
        others: definitions of the clusters a note may move to.
        c: one cluster name.
        item: schema of one audit item.
        req: the request before its id is added."""
    p = prompt()
    rows = cluster_notes(notes[notes["narrator"] == narrator], MODES[expr][0] or PASS7_CLUSTERS).sort_values(["start", "nid"], kind="stable")
    blocks = []
    for (start, end), g in rows.groupby(["start", "end"], sort=True):
        lines = "\n".join(f'  note {r.nid} (cluster: {r.note_cluster}): "{r.note}"' for r in g.itertuples())
        blocks.append(f"{C.passage(narrator, int(start), int(end), WIDTH)}\n{lines}")
    others = "\n".join(f"- {c}: {C.prompts()['clusters'][c]}" for c in C.CLUSTERS if c not in (MODES[expr][0] or PASS7_CLUSTERS + ["Age"]))
    item = {"type": "object", "additionalProperties": False, "required": ["id", "decision", "cluster", "reason"],
            "properties": {"id": {"type": "string"}, "decision": {"type": "string", "enum": ["keep", "move", "drop"]},
                           "cluster": {"type": "string"}, "reason": {"type": "string"}}}
    req = dict(pipeline=f"audit{MODES[expr][2]}", narrator=narrator, group="all", sample=0, model=model, system=p[f"system{MODES[expr][2]}"],
               transcript="", task=p[f"task{MODES[expr][2]}"].format(clusters=others, narrator=narrator, items="\n\n".join(blocks)),
               schema={"type": "object", "additionalProperties": False, "required": ["audit"],
                       "properties": {"audit": {"type": "array", "items": item}}})
    return dict(req, id=C.request_id(req))


def build_clusters(notes, responses, expr=None):
    """Takes:
        notes: notes table with nid ids.
        responses: list of cached model responses.
        expr: pass mode key in MODES (None for pass 7).
    Returns:
        A tuple: the final notes, a table with one row per note read and its decision, and a dict of counts.
    Purpose:
        A move must go to a known cluster outside the pass's forbidden list (MODES: for pass 7 the clusters it reads; for passes 9 to 11 the read cluster plus Age, Hometown and Hobbies/Affinities), else the note stays. A move into Race, Religion, Sexual Orientation or Pronouns drops the note if the narrator already has one there. A narrator keeps at most MAX_HOMETOWN Hometown notes (the earliest).
    Variables:
        by_id: responses keyed by request id.
        model: model settings for opus.
        pink: set of pink (narrator, note) pairs.
        log: decision rows.
        drop_idx: row labels to drop.
        new_cluster: new cluster by row label.
        unanswered: number of notes read whose narrator's request has no answer yet.
        one_each: identity clusters that hold one note per narrator.
        taken: (narrator, cluster) pairs already used in one_each.
        r: one note row.
        hometown: Hometown notes kept per narrator.
        read: the notes read by this pass.
        narrator: the narrator being handled.
        ans: answers by note id.
        a: the answer for the note.
        d: the decision (may change to keep or drop).
        why: reason text for the log.
        target: cluster the note ends up in.
        c: the cluster named by a move, or one cluster in the final table.
        out: the final notes table.
        i: row label.
        before: row count before removing duplicates.
        overlap_dropped: overlapped notes dropped.
        back: flags of rows that became a pink row.
        k: a (narrator, note) pair.
        v: a count in the decision counts.
        decisions: the decision table."""
    by_id = {r["id"]: r for r in responses}
    model = dict(load_config("configs/expansion.yaml")["models"]["opus"], alias="opus")
    pink = pink_keys()
    log, drop_idx, new_cluster, unanswered = [], set(), {}, 0
    one_each = [c for c in IDENTITY_CLUSTERS if c != "Identity Self-Description"]
    taken = {(r.narrator, r.note_cluster) for r in notes.itertuples() if r.note_cluster in one_each}
    hometown = {}
    read = cluster_notes(notes, MODES[expr][0] or PASS7_CLUSTERS)
    for narrator in sorted(read["narrator"].unique()):
        ans = answers(narrator, cluster_request(narrator, notes, model, expr), by_id)
        for r in read[read["narrator"] == narrator].sort_values(["start", "nid"], kind="stable").itertuples():
            a = ans.get(r.nid)
            if a is None:
                unanswered += not ans
                d, why, target = "skipped", "model skipped it; kept", r.note_cluster
            else:
                d, why, target = a["decision"], a["reason"], r.note_cluster
                if d == "move":
                    c = a["cluster"]
                    if c not in C.CLUSTERS or c in (MODES[expr][1] or PASS7_CLUSTERS) or c == "Age":
                        d, why = "keep", f"invalid move target {c!r}; kept"
                    elif c in one_each and (narrator, c) in taken:
                        d, why = "drop", f"{c} already has a note of this narrator"
                    else:
                        target, why = c, f"moved to {c}"
                        taken.add((narrator, c))
            if d != "drop" and target == "Hometown":
                hometown[narrator] = hometown.get(narrator, 0) + 1
                if hometown[narrator] > MAX_HOMETOWN:
                    d, why, target = "drop", f"more than {MAX_HOMETOWN} Hometown notes", r.note_cluster
            if d == "drop":
                drop_idx.add(r.Index)
            elif target != r.note_cluster:
                new_cluster[r.Index] = target
            log.append(dict(narrator=narrator, nid=r.nid, cluster=r.note_cluster, before=r.note, decision=d, after=target, why=why))
    out = notes.drop(index=list(drop_idx))
    out = out.assign(note_cluster=[new_cluster.get(i, c) for i, c in zip(out.index, out["note_cluster"])]).drop(columns="nid")
    before = len(out)
    out = out.drop_duplicates(["narrator", "note"]).reset_index(drop=True)
    out, overlap_dropped = drop_overlaps(out)
    back = pd.Series([k in pink for k in zip(out["narrator"], out["note"])], index=out.index, dtype=bool)
    out = out[~back].reset_index(drop=True)
    decisions = pd.DataFrame(log, columns=["narrator", "nid", "cluster", "before", "decision", "after", "why"])
    return out, decisions, dict(unanswered=unanswered, overlap_dropped=overlap_dropped,
                                **{k: v for k, v in decisions["decision"].value_counts().to_dict().items()}, final_notes=len(out))


def build_expression(notes, responses):
    """Takes:
        notes: notes table with nid ids.
        responses: list of cached model responses.
    Returns:
        Same as build_clusters: the final notes, the decision table and counts.
    Purpose:
        Pass 9: runs build_clusters for Gender Expression notes."""
    return build_clusters(notes, responses, expr="expression")


def expression_request(narrator, notes, model):
    """Takes:
        narrator: narrator whose notes are sent.
        notes: notes table with nid ids.
        model: model settings dict put in the request.
    Returns:
        A request dict, as cluster_request returns.
    Purpose:
        Pass 9: builds the request for Gender Expression notes."""
    return cluster_request(narrator, notes, model, expr="expression")


def career_notes(notes):
    """Takes:
        notes: notes table.
    Returns:
        The Career/Work rows.
    Purpose:
        Selects the notes read by pass 11."""
    return cluster_notes(notes, CAREER)


def build_career(notes, responses):
    """Takes:
        notes: notes table with nid ids.
        responses: list of cached model responses.
    Returns:
        Same as build_clusters: the final notes, the decision table and counts.
    Purpose:
        Pass 11: runs build_clusters for Career/Work notes."""
    return build_clusters(notes, responses, expr="career")


def career_request(narrator, notes, model):
    """Takes:
        narrator: narrator whose notes are sent.
        notes: notes table with nid ids.
        model: model settings dict put in the request.
    Returns:
        A request dict, as cluster_request returns.
    Purpose:
        Pass 11: builds the request for Career/Work notes."""
    return cluster_request(narrator, notes, model, expr="career")


def build_community(notes, responses):
    """Takes:
        notes: notes table with nid ids.
        responses: list of cached model responses.
    Returns:
        Same as build_clusters: the final notes, the decision table and counts.
    Purpose:
        Pass 10: runs build_clusters for Community notes."""
    return build_clusters(notes, responses, expr="community")


def community_request(narrator, notes, model):
    """Takes:
        narrator: narrator whose notes are sent.
        notes: notes table with nid ids.
        model: model settings dict put in the request.
    Returns:
        A request dict, as cluster_request returns.
    Purpose:
        Pass 10: builds the request for Community notes."""
    return cluster_request(narrator, notes, model, expr="community")


def dedupe_request(narrator, notes, model):
    """Takes:
        narrator: narrator whose notes are sent.
        notes: notes table with nid ids.
        model: model settings dict put in the request.
    Returns:
        A dict, one request with a cached-answer id, holding every note of the narrator grouped by cluster.
    Purpose:
        Builds the pass 8 request that asks which notes repeat another note.
    Variables:
        p: the prompt dict.
        rows: the narrator's notes sorted by cluster, start and id.
        blocks: text blocks, one per cluster.
        c: one cluster name.
        g: the notes of one cluster.
        r: one note row.
        item: schema of one duplicate group.
        req: the request before its id is added."""
    p = prompt()
    rows = notes[notes["narrator"] == narrator].sort_values(["note_cluster", "start", "nid"], kind="stable")
    blocks = ["\n".join([f"{c}:"] + [f'  note {r.nid}: "{r.note}"' for r in g.itertuples()]) for c, g in rows.groupby("note_cluster", sort=True)]
    item = {"type": "object", "additionalProperties": False, "required": ["keep", "drop", "reason"],
            "properties": {"keep": {"type": "string"}, "drop": {"type": "array", "items": {"type": "string"}}, "reason": {"type": "string"}}}
    req = dict(pipeline="audit8", narrator=narrator, group="all", sample=0, model=model, system=p["system8"],
               transcript="", task=p["task8"].format(narrator=narrator, items="\n\n".join(blocks)),
               schema={"type": "object", "additionalProperties": False, "required": ["groups"],
                       "properties": {"groups": {"type": "array", "items": item}}})
    return dict(req, id=C.request_id(req))


def build_dedupe(notes, responses):
    """Takes:
        notes: notes table with nid ids (pass 7 output).
        responses: list of cached model responses.
    Returns:
        A tuple: the notes without dropped duplicates, a table with one row per dropped note, and a dict of counts.
    Purpose:
        Only deletes notes. A group is valid when its kept note and every dropped note belong to this narrator and one cluster; an invalid group is ignored. A note is dropped once.
    Variables:
        by_id: responses keyed by request id.
        r: one cached response.
        model: model settings for opus.
        log: decision rows.
        drop_idx: (narrator, note id) pairs to drop.
        unanswered: count of narrators with no answer.
        ignored: count of invalid groups.
        narrator: the narrator being handled.
        req: that narrator's request.
        resp: the parsed model reply, or None.
        mine: the narrator's notes indexed by note id.
        g: one duplicate group.
        ids: the kept note id followed by the dropped ids.
        i: a note id.
        a: narrator name while filtering rows.
        b: note id while filtering rows.
        out: the notes that remain."""
    by_id = {r["id"]: r for r in responses}
    model = dict(load_config("configs/expansion.yaml")["models"]["opus"], alias="opus")
    log, drop_idx, unanswered, ignored = [], set(), 0, 0
    for narrator in sorted(notes["narrator"].unique()):
        req = dedupe_request(narrator, notes, model)
        resp = (by_id.get(req["id"]) or {}).get("parsed")
        if resp is None:
            unanswered += 1
            continue
        mine = notes[notes["narrator"] == narrator].set_index("nid")
        for g in resp.get("groups", []):
            ids = [g["keep"]] + list(g["drop"])
            if (not g["drop"] or g["keep"] in g["drop"] or any(i not in mine.index for i in ids)
                    or mine.loc[ids, "note_cluster"].nunique() != 1):
                ignored += 1
                log.append(dict(narrator=narrator, keep=g["keep"], dropped="", cluster="", kept_note="", dropped_note="", why=f"ignored invalid group: {g['reason']}"))
                continue
            for i in g["drop"]:
                if (narrator, i) in drop_idx or i == g["keep"] or (narrator, g["keep"]) in drop_idx:
                    continue
                drop_idx.add((narrator, i))
                log.append(dict(narrator=narrator, keep=g["keep"], dropped=i, cluster=mine.at[i, "note_cluster"],
                                kept_note=mine.at[g["keep"], "note"], dropped_note=mine.at[i, "note"], why=g["reason"]))
    out = notes[[(a, b) not in drop_idx for a, b in zip(notes["narrator"], notes["nid"])]].drop(columns="nid").reset_index(drop=True)
    return out, pd.DataFrame(log, columns=["narrator", "keep", "dropped", "cluster", "kept_note", "dropped_note", "why"]), dict(
        unanswered=unanswered, dropped=len(drop_idx), groups_ignored=ignored, final_notes=len(out))


def pink_split():
    """Takes:
        Nothing.
    Returns:
        A pair of tables: the pink rows of example narrators, and the held-out pink rows (not examples and not shown in the prompt).
    Purpose:
        Separates pink rows used in the prompt from those used to measure recall.
    Variables:
        pink: table of pink rows.
        ex: flags of rows from example narrators.
        shown: flags of rows shown in the prompt.
        k: a (narrator, note) pair."""
    pink = pd.read_csv(PINK)
    pink["note"] = pink["note"].str.strip().str.strip('"')
    ex = pink["narrator"].isin(EXAMPLE_NARRATORS)
    shown = pd.Series([k in SHOWN_IN_PROMPT for k in zip(pink["narrator"], pink["note"])], index=pink.index)
    return pink[ex], pink[~ex & ~shown]


def pilot_notes(notes):
    """Takes:
        notes: atomic notes table.
    Returns:
        The rows that match a pink row by narrator and note text.
    Purpose:
        Selects the pilot set of notes for the cheap pink-only run.
    Variables:
        pink: table of pink rows.
        keys: set of (narrator, note) pairs of pink rows.
        mine: flags of matching rows.
        n: narrator name.
        t: note text."""
    pink = pd.read_csv(PINK)
    keys = set(zip(pink["narrator"], pink["note"].str.strip().str.strip('"')))
    mine = [(n, t.strip().strip('"')) in keys for n, t in zip(notes["narrator"], notes["note"])]
    return notes[mine]


def score(notes, responses):
    """Takes:
        notes: notes table with nid ids.
        responses: list of cached model responses.
    Returns:
        A tuple: the held-out pink rows with their answers, flags that mark which were not kept, and a table of the gold notes with their answers.
    Purpose:
        Measures recall on held-out pink rows and the keep rate on gold, using only cached answers.
    Variables:
        by_id: responses keyed by request id.
        model: model settings for opus.
        held: held-out pink rows.
        pilot: pilot notes.
        rows: one result row per pilot note.
        narrator: the narrator being handled.
        ans: answers by note id.
        r: one note row.
        a: the answer for it.
        res: table of pilot results.
        pink: results limited to held-out pink rows.
        flagged: flags of rows the audit would change.
        gold: the gold notes.
        grows: one result row per gold note.
        g: table of gold results.
        _: unused first item of pink_split."""
    by_id = {r["id"]: r for r in responses}
    model = dict(load_config("configs/expansion.yaml")["models"]["opus"], alias="opus")
    _, held = pink_split()
    pilot = pilot_notes(notes)  # `notes` already has ids (with_ids on the full set, as in `run`)
    rows = []
    for narrator in sorted(pilot["narrator"].unique()):
        ans = answers(narrator, request(narrator, pilot, model, hint=False), by_id)
        for r in pilot[pilot["narrator"] == narrator].itertuples():
            a = ans.get(r.nid)
            rows.append(dict(narrator=narrator, note=r.note.strip().strip('"'), decision=a["decision"] if a else "unanswered",
                             category=a["category"] if a else "", reason=a["reason"] if a else ""))
    res = pd.DataFrame(rows)
    pink = res.merge(held[["narrator", "note"]], on=["narrator", "note"], how="inner")
    flagged = pink["decision"].isin(["split", "fix", "recluster", "drop"])
    gold = gold_notes()
    grows = []
    for narrator in sorted(gold["narrator"].unique()):
        ans = answers(narrator, gold_request(narrator, gold, model), by_id)
        for r in gold[gold["narrator"] == narrator].itertuples():
            a = ans.get(r.nid)
            grows.append(dict(narrator=narrator, note=r.note, cluster=r.note_cluster,
                              decision=a["decision"] if a else "unanswered", category=a["category"] if a else "",
                              reason=a["reason"] if a else ""))
    g = pd.DataFrame(grows)
    return pink, flagged, g


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing.
    Purpose:
        Command line entry. Picks the pass from the flags, then sends the requests (run, gold), writes the final notes and decisions (build) or prints the scores (score).
    Errors:
        SystemExit stops the run when --pass2 and --pass3 are both given, when a pass flag is combined with other pass flags or with an action it does not support, or when a build finds narrators with no answer yet.
    Variables:
        ap: the argument parser.
        args: the parsed command line options.
        flag: name of a pass option being tried.
        name: label of that pass.
        src: default input file of that pass.
        dst: default output file of that pass.
        dec: decisions file of that pass.
        builder: build function of that pass.
        requester: request function of that pass.
        keycols: function that selects the notes a pass reads, or None.
        f: one pass option name.
        notes: the notes table.
        cfg: settings from configs/expansion.yaml.
        model: model settings for opus.
        out: final notes table.
        decisions: decision table.
        counts: counts of what happened.
        sel: notes the pass reads.
        reqs: the requests to send.
        n: one narrator name.
        sc: notes selected for the pass.
        decisions_path: where the decisions file goes.
        later: True for pass 2 or 3.
        gold: the gold notes.
        pink: held-out pink results (score action).
        flagged: flags of rows not kept.
        g: gold results.
        kept: flags of gold notes the audit kept."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["run", "gold", "build", "score"])
    ap.add_argument("--notes", default=str(NOTES))
    ap.add_argument("--narrators", nargs="+")
    ap.add_argument("--only-pink", action="store_true")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-hint", action="store_true", help="do not mark pink rows as flagged (held-out validation)")
    ap.add_argument("--pass2", action="store_true",
                    help="second pass over the first pass's final notes (duplicates, dependent halves, brackets)")
    ap.add_argument("--pass3", action="store_true",
                    help="third pass over the second pass's notes (first person, understandable alone)")
    ap.add_argument("--fillers", action="store_true",
                    help="pass 4: remove spoken fillers (um, filler like, you know...) from pass 3's notes")
    ap.add_argument("--identity", action="store_true",
                    help="pass 5: one note per narrator in Race, Religion, Sexual Orientation, Pronouns, Identity Self-Description")
    ap.add_argument("--character", action="store_true",
                    help="pass 6: Personality/Characteristics holds character; list notes are split one per item")
    ap.add_argument("--clusters", action="store_true",
                    help="pass 7: Identity Self-Description holds gender identity, Hometown where the narrator is from, Hobbies hobbies")
    ap.add_argument("--dedupe", action="store_true",
                    help="pass 8: drop notes that repeat another note of the same narrator and cluster")
    ap.add_argument("--expression", action="store_true",
                    help="pass 9: Gender Expression holds what the narrator does or how they present; plain identity statements move to Identity Self-Description")
    ap.add_argument("--community", action="store_true",
                    help="pass 10: Community holds only belonging to a group (a congregation, team, club, online or friend group)")
    ap.add_argument("--career", action="store_true",
                    help="pass 11: Career/Work holds one note per field or occupation (more for a switch or a distinct aspect)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.pass2 and args.pass3:
        raise SystemExit("choose --pass2 or --pass3")
    for flag, name, src, dst, dec, builder, requester, keycols in (
            ("clusters", "pass 7", OUT6, OUT7, DECISIONS7, build_clusters, cluster_request, cluster_notes),
            ("dedupe", "pass 8", OUT7, OUT8, DECISIONS8, build_dedupe, dedupe_request, None),
            ("expression", "pass 9", OUT8, OUT9, DECISIONS9, build_expression, expression_request, expression_notes),
            ("community", "pass 10", OUT9, OUT10, DECISIONS10, build_community, community_request, community_notes),
            ("career", "pass 11", OUT10, OUT11, DECISIONS11, build_career, career_request, career_notes)):
        if not getattr(args, flag):
            continue
        if any([args.pass2, args.pass3, args.fillers, args.identity, args.character]) or args.action not in ("run", "build") or sum(
                bool(getattr(args, f)) for f in ("clusters", "dedupe", "expression", "community", "career")) > 1:
            raise SystemExit(f"--{flag} is {name}: only run or build, without the other pass flags")
        args.notes = args.notes if args.notes != str(NOTES) else str(src)
        args.out = args.out or str(dst)
        notes = with_ids(pd.read_csv(args.notes))
        if args.narrators:
            notes = notes[notes["narrator"].isin(args.narrators)]
        cfg = load_config("configs/expansion.yaml")
        model = dict(cfg["models"]["opus"], alias="opus")
        if args.action == "build":
            out, decisions, counts = builder(notes, llm.load_responses("opus"))
            if counts["unanswered"]:
                raise SystemExit(f"{counts['unanswered']} narrators have no answer yet: run first ({counts})")
            out.to_csv(args.out, index=False)
            decisions.to_csv(dec if not args.narrators else str(args.out) + ".decisions.csv", index=False)
            return print(f"wrote {args.out}: {counts}")
        sel = keycols(notes) if keycols else notes
        reqs = [requester(n, notes, model) for n in sorted(sel["narrator"].unique())]
        return run_requests(reqs, cfg, args)
    if args.character:
        if args.pass2 or args.pass3 or args.fillers or args.identity or args.action not in ("run", "build"):
            raise SystemExit("--character is pass 6: only run or build, without the other pass flags")
        args.notes = args.notes if args.notes != str(NOTES) else str(OUT5)
        args.out = args.out or str(OUT6)
        notes = with_ids(pd.read_csv(args.notes))
        if args.narrators:
            notes = notes[notes["narrator"].isin(args.narrators)]
        cfg = load_config("configs/expansion.yaml")
        model = dict(cfg["models"]["opus"], alias="opus")
        if args.action == "build":
            out, decisions, counts = build_character(notes, llm.load_responses("opus"))
            if counts["unanswered"]:
                raise SystemExit(f"{counts['unanswered']} notes have no answer yet: run first ({counts})")
            out.to_csv(args.out, index=False)
            decisions.to_csv(DECISIONS6, index=False)
            return print(f"wrote {args.out}: {counts}")
        reqs = [character_request(n, notes, model) for n in sorted(character_notes(notes)["narrator"].unique())]
        return run_requests(reqs, cfg, args)
    if args.identity:
        if args.pass2 or args.pass3 or args.fillers or args.action not in ("run", "build"):
            raise SystemExit("--identity is pass 5: only run or build, without the other pass flags")
        args.notes = args.notes if args.notes != str(NOTES) else str(OUT4)
        args.out = args.out or str(OUT5)
        notes = with_ids(pd.read_csv(args.notes))
        if args.narrators:
            notes = notes[notes["narrator"].isin(args.narrators)]
        cfg = load_config("configs/expansion.yaml")
        model = dict(cfg["models"]["opus"], alias="opus")
        if args.action == "build":
            out, decisions, counts = build_identity(notes, llm.load_responses("opus"))
            if counts["unanswered"]:
                raise SystemExit(f"{counts['unanswered']} identity notes have no answer yet: run first ({counts})")
            out.to_csv(args.out, index=False)
            decisions.to_csv(DECISIONS5, index=False)
            return print(f"wrote {args.out}: {counts}")
        sc = identity_notes(notes)
        reqs = [identity_request(n, notes, model) for n in sorted(sc["narrator"].unique())]
        return run_requests(reqs, cfg, args)
    if args.fillers:
        if args.pass2 or args.pass3 or args.action not in ("run", "build"):
            raise SystemExit("--fillers is pass 4: only run or build, without --pass2/--pass3")
        args.notes = args.notes if args.notes != str(NOTES) else str(OUT3)
        args.out = args.out or str(OUT4)
        notes = with_ids(pd.read_csv(args.notes))
        if args.narrators:
            notes = notes[notes["narrator"].isin(args.narrators)]
        cfg = load_config("configs/expansion.yaml")
        model = dict(cfg["models"]["opus"], alias="opus")
        if args.action == "build":
            out, decisions, counts = build_fillers(notes, llm.load_responses("opus"))
            if counts["unanswered"]:
                raise SystemExit(f"{counts['unanswered']} screened notes have no answer yet: run first ({counts})")
            out.to_csv(args.out, index=False)
            decisions.to_csv(DECISIONS4, index=False)
            return print(f"wrote {args.out}: {counts}")
        sc = screened(notes)
        reqs = [filler_request(n, sc, model) for n in sorted(sc["narrator"].unique())]
        return run_requests(reqs, cfg, args)
    if args.pass2:
        args.notes = args.notes if args.notes != str(NOTES) else str(OUT)
    if args.pass3:
        args.notes = args.notes if args.notes != str(NOTES) else str(OUT2)
    args.out = args.out or str(OUT3 if args.pass3 else OUT2 if args.pass2 else OUT)
    decisions_path = DECISIONS3 if args.pass3 else DECISIONS2 if args.pass2 else DECISIONS
    later = args.pass2 or args.pass3
    cfg = load_config("configs/expansion.yaml")
    model = dict(cfg["models"]["opus"], alias="opus")
    if args.action == "gold":
        gold = gold_notes()
        reqs = [gold_request(n, gold, model) for n in sorted(gold["narrator"].unique())]
    else:
        notes = with_ids(pd.read_csv(args.notes))
        if args.narrators:
            notes = notes[notes["narrator"].isin(args.narrators)]
        if args.only_pink:
            notes = pilot_notes(notes)
        if args.action == "build":
            out, decisions, counts = build(notes, llm.load_responses("opus"), not args.no_hint and not later, args.pass2, args.pass3)
            if counts["unanswered"] and not (args.pass3 and counts["unanswered"] <= counts.get("skipped_ok", 0)):
                raise SystemExit(f"{counts['unanswered']} notes have no answer yet: run the audit first ({counts})")
            out.to_csv(args.out, index=False)
            decisions.to_csv(decisions_path, index=False)
            print(f"wrote {args.out}: {counts}")
            return
        if args.action == "score":
            pink, flagged, g = score(notes, llm.load_responses("opus"))
            print(f"held-out pink rows: {len(pink)}, flagged {int(flagged.sum())} ({flagged.mean():.3f})")
            print(pink.assign(flagged=flagged).groupby("category").size().to_string())
            kept = g["decision"].isin(["keep", "recluster"])  # gold's clusters are the team's, not audited
            print(f"gold: {len(g)} notes, kept {int(kept.sum())} ({kept.mean():.3f}), "
                  f"unanswered {int((g['decision'] == 'unanswered').sum())}")
            pink.assign(flagged=flagged).to_csv(OUTPUTS / "expansion" / "audit_pink_check.csv", index=False)
            g[~kept].to_csv(OUTPUTS / "expansion" / "audit_gold_flagged.csv", index=False)
            return
        reqs = [request(n, notes, model, not args.no_hint and not later, args.pass2, args.pass3) for n in sorted(notes["narrator"].unique())]
    run_requests(reqs, cfg, args)


def run_requests(reqs, cfg, args):
    """Takes:
        reqs: list of request dicts.
        cfg: settings from configs/expansion.yaml, used for prices.
        args: parsed options (uses dry_run and batch).
    Returns:
        Nothing.
    Purpose:
        Skips requests that already have an answer, prints a token estimate, and with --dry-run also a cost estimate; otherwise sends the rest and prints the run cost.
    Variables:
        todo: requests with no cached answer.
        chars: total characters of the pending prompts.
        r: one request.
        prices: opus price table.
        new: responses just received.
        row: one new response."""
    todo = llm.pending(reqs, "opus")
    chars = sum(len(r["system"]) + len(r["task"]) for r in todo)
    print(f"{len(reqs)} requests, {len(todo)} to run, about {chars / 3.5 / 1e6:.2f}M input tokens")
    if args.dry_run:
        prices = cfg["models"]["opus"]["usd_per_mtok"]
        print(f"estimated cost (batch): ${chars / 3.5 / 1e6 * prices['input'] / 2 + len(todo) * 30e3 / 1e6 * prices['output'] / 2:.2f}")
        return
    new = llm.run_api(todo, "opus", args.batch)
    for row in new:
        print(f"  {row['id']} {row['stop_reason']} out={row['usage']['output_tokens']}")
    print(f"estimated cost of this run: ${llm.cost(new, cfg['models']['opus']['usd_per_mtok']):.2f}")


if __name__ == "__main__":
    main()

"""Builds, gates and merges the model requests that collect candidate notes from interview transcripts.
This is shared code for the notes data expansion (silver notes from transcripts). It writes the prompts for each
narrator, checks that a prompt never contains that narrator's own hand-picked notes, and keeps only picks whose quote
appears word for word in the narrator's own speech. It also votes and merges picks from several models and runs.
Input: data/transcripts (text, turns, manifest), data/expansion (gold links and review) and configs/expansion_prompts.yaml.
Output: lists of request dicts and pick tables (pandas DataFrames); the scripts that call it write the files.
Names:
    TDIR: folder with the transcripts (text, turns and manifest).
    EXP: folder with the expansion data (hand-picked notes with source spans).
    PROMPTS: path of the prompt file; its hash must be frozen before test narrators run.
    DEV: the three narrators used to develop prompts; the other gold narrators are the test set.
    GROUPS: cluster names (note topics) grouped into five families; P1 sends one request per family.
    CLUSTERS: all cluster names in one tuple.
    PAGE_HEADER: pattern for a page's running header, which is not narrator speech.
    JUDGE_SCHEMA: the answer format for the same-fact judge (one boolean)."""
import functools
import hashlib
import json
import re

import pandas as pd
import yaml

from averagemeout import transcripts as T
from averagemeout.data import ROOT, file_sha256, load_notes, read_csv_exact

TDIR, EXP = ROOT / "data" / "transcripts", ROOT / "data" / "expansion"
PROMPTS = ROOT / "configs" / "expansion_prompts.yaml"
DEV = ("Alyssa Pariah", "Aiden Simon", "Amaree Jael")  # prompt development; the other 14 gold narrators are test
GROUPS = {
    "identity": ("Identity Self-Description", "Gender Discovery", "Gender Expression/Social Experiments", "Pronouns",
                 "Transitioning"),
    "demographics": ("Age", "Hometown", "Race", "Religion", "Sexual Orientation"),
    "life": ("Academics", "Career/Work", "Hobbies/Affinities", "Media/Entertainment", "Fashion/Appearance"),
    "social": ("Community", "Representation/Influence", "Alienation/Isolation/Bullying", "Safety Concerns"),
    "personality": ("Personality/Characteristics",),
}
CLUSTERS = tuple(c for group in GROUPS.values() for c in group)


@functools.cache
def transcript(narrator):
    """Takes:
        narrator: the narrator's name.
    Returns:
        A tuple (text, folded, index): the raw transcript text, its folded form, and the map from folded to raw positions (see transcripts.fold_with_map).
    Purpose:
        Loads one narrator's transcript once and caches it."""
    text = (TDIR / "text" / f"{T.slug(narrator)}.txt").read_text(encoding="utf-8")
    return (text, *T.fold_with_map(text))


@functools.cache
def narrator_turns(narrator):
    """Takes:
        narrator: the narrator's name.
    Returns:
        A tuple of (start, end) character spans of the narrator's own speech.
    Purpose:
        Takes each turn marked as the narrator's in data/transcripts/turns/<slug>.csv and cuts it where another speaker's label starts inside it, because the PDF text sometimes runs a reply into the narrator's line. The result is cached.
    Variables:
        t: the turns table for this narrator.
        roles: speaker label to its role.
        inline: a pattern that finds any known speaker label inside a turn.
        mine: True while the current piece of the turn is the narrator's speech.
        m: one regex match of another speaker's label inside a turn.
        a: start of a span.
        b: end of a span."""
    t = pd.read_csv(TDIR / "turns" / f"{T.slug(narrator)}.csv")
    roles = dict(zip(t["label"], t["role"]))
    inline = re.compile(r"(?<=\s)(" + "|".join(map(re.escape, sorted(roles, key=len, reverse=True))) + r"):\s")
    text, spans = transcript(narrator)[0], []
    for start, end in zip(t.loc[t["role"] == "narrator", "start"].tolist(), t.loc[t["role"] == "narrator", "end"].tolist()):
        mine = True
        for m in inline.finditer(text, start, end):
            if mine:
                spans.append((start, m.start()))
            mine, start = roles[m.group(1)] == "narrator", m.end()
        if mine:
            spans.append((start, end))
    return tuple((a, b) for a, b in spans if b > a)


def in_narrator_turn(narrator, start, end):
    """Takes:
        narrator: the narrator's name.
        start: start offset of the span.
        end: end offset of the span.
    Returns:
        True if the span lies fully inside one of the narrator's own turns, else False.
    Purpose:
        Tells whether a transcript span is the narrator's own speech.
    Variables:
        s: start of a narrator turn.
        e: end of a narrator turn."""
    return any(s <= start and end <= e for s, e in narrator_turns(narrator))


PAGE_HEADER = re.compile(r"NYC\s*TOHP")  # a page's running header ("NYC TOHP Transcript #001: ...", "NYC TOHP# 232: ...")


def word_char(c):
    """Takes:
        c: one character.
    Returns:
        True if the character is a letter, digit or apostrophe, else False.
    Purpose:
        Decides whether a character can be part of a word."""
    return c.isalpha() or c.isdigit() or c in "'’"


def whole_words(text, start, end):
    """Takes:
        text: the full transcript text.
        start: start offset of the span.
        end: end offset of the span.
    Returns:
        True if the span does not cut through a word at either end, else False.
    Purpose:
        Rejects spans that begin or end in the middle of a word."""
    return not ((start > 0 and word_char(text[start - 1]) and word_char(text[start])) or
                (end < len(text) and word_char(text[end - 1]) and word_char(text[end])))


def locate(quote, narrator, narrator_only=False):
    """Takes:
        quote: the text to find.
        narrator: the narrator whose transcript is searched.
        narrator_only: if True, only count a match that lies inside the narrator's own turns and cuts no word.
    Returns:
        A (start, end) span in the raw transcript of the first matching occurrence, or None if there is none.
    Purpose:
        Finds a quote word for word in a transcript after folding both. Quotes shorter than two words are never found. With narrator_only, a match that starts or ends inside a word is skipped.
    Variables:
        q: the folded quote, with spaces and double quotes trimmed.
        i: position of the current match in the folded text, or -1 when there is none."""
    text, folded, index = transcript(narrator)
    q = T.fold_with_map(quote)[0].strip(' "')
    i = folded.find(q) if len(q.split()) >= 2 else -1
    while i >= 0:
        span = (index[i], index[i + len(q) - 1] + 1)
        if not narrator_only or (in_narrator_turn(narrator, *span) and whole_words(text, *span)):
            return span
        i = folded.find(q, i + 1)
    return None


def overlap(a, b):
    """Takes:
        a: first (start, end) span.
        b: second (start, end) span.
    Returns:
        The number of characters the two spans share (0 if they do not touch).
    Purpose:
        Measures how much two spans overlap."""
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


@functools.cache
def gold(exp=EXP):
    """Takes:
        exp: the expansion data folder (default EXP).
    Returns:
        A DataFrame with one row per hand-picked note: sheet_row, narrator, cluster, note_text, method, start, end, status.
    Purpose:
        Loads the hand-picked notes with their source spans; decisions in link_review.csv override the automatic links. Status is linked (automatic), confirmed or corrected (reviewed), unlinked (reviewed, no source span, start = end = -1) or provisional (flagged for review, not yet reviewed). The result is cached.
    Errors:
        Raises ValueError when a review row gives a corrected source that is not verbatim in the transcript; this stops the run.
    Variables:
        links: the automatic links table.
        review: the review decisions, indexed by sheet_row.
        rows: the output rows.
        r: one link row as a dict.
        span: the (start, end) of the note's source.
        v: the review row for this note.
        answer: the reviewer's yes or no, lowercased.
        fix: the reviewer's corrected source text."""
    links = read_csv_exact(exp / "gold_links.csv")
    review = read_csv_exact(exp / "link_review.csv").set_index("sheet_row")
    rows = []
    for r in links.to_dict("records"):
        span, status = (int(r["start"]), int(r["end"])), "provisional" if r["needs_review"] == "True" else "linked"
        if r["sheet_row"] in review.index:
            v = review.loc[r["sheet_row"]]
            answer, fix = v["correct"].strip().lower(), v["corrected_source"].strip()
            if answer in ("y", "yes"):
                status = "confirmed"
            elif answer in ("n", "no") and fix:
                span, status = locate(fix, r["narrator"]), "corrected"
                if span is None:
                    raise ValueError(f"link_review row {r['sheet_row']}: corrected_source is not verbatim in the transcript")
            elif answer in ("n", "no"):
                span, status = (-1, -1), "unlinked"
        rows.append(dict(sheet_row=int(r["sheet_row"]), narrator=r["narrator"], cluster=r["cluster"],
                         note_text=r["note_text"], method=r["method"], start=span[0], end=span[1], status=status))
    return pd.DataFrame(rows)


def words(text):
    """Takes:
        text: any text.
    Returns:
        A list of lowercase words (letters, digits, apostrophes) from the folded text.
    Purpose:
        Splits text into comparable words."""
    return re.findall(r"[a-z0-9']+", T.fold_with_map(text)[0])


@functools.cache
def _note_grams(narrator, n):
    """Takes:
        narrator: the narrator's name.
        n: the length of each word group.
    Returns:
        A frozenset of word tuples (n-grams) taken from the narrator's own notes; a note shorter than n words counts as one whole group.
    Purpose:
        Prepares the word groups used to detect leakage of a narrator's own notes. The result is cached.
    Variables:
        notes: the table of all notes.
        grams: the word groups collected so far.
        w: the words of one note.
        i: start position of a word group inside a note.
        g: one word group."""
    notes = load_notes()
    grams = set()
    for note in notes.loc[notes["speaker_name"] == narrator, "note_text"]:
        w = words(note)
        grams |= {tuple(w)} if len(w) < n else {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
    return frozenset(g for g in grams if g)


def leak(text, narrator, n=6):
    """Takes:
        text: the text to search.
        narrator: whose notes may have leaked.
        n: how many words in a group.
    Returns:
        The first run of words from the narrator's notes found in the text as a string, or None.
    Purpose:
        Detects a narrator's own note (n words, or a whole shorter note) appearing in a prompt or example.
    Variables:
        hay: the text as space-padded words, so matches align on word edges.
        g: one word group from the narrator's notes."""
    hay = f" {' '.join(words(text))} "
    return next((" ".join(g) for g in _note_grams(narrator, n) if f" {' '.join(g)} " in hay), None)


def check_leakage(req):
    """Takes:
        req: a request dict with system, task and narrator.
    Returns:
        Nothing.
    Purpose:
        Makes sure the narrator's own notes are not in the prompt text.
    Errors:
        Raises ValueError when a note of the narrator appears in the prompt; this stops the run.
    Variables:
        hit: the leaked word run, if any."""
    hit = leak(req["system"] + "\n" + req["task"], req["narrator"])
    if hit:
        raise ValueError(f"{req['narrator']}'s own note appears in the prompt: {hit!r}")


def check_frozen(narrators, frozen_sha256):
    """Takes:
        narrators: the narrator names about to run.
        frozen_sha256: the prompt-file hash frozen in configs/expansion.yaml.
    Returns:
        Nothing.
    Purpose:
        Lets test narrators run only once the prompt file matches the frozen hash.
    Errors:
        Raises PermissionError when a test narrator is requested and the prompt file hash differs; this stops the run.
    Variables:
        test: the requested narrators that are not dev narrators."""
    test = sorted(set(narrators) - set(DEV))
    if test and file_sha256(PROMPTS) != frozen_sha256:
        raise PermissionError(f"configs/expansion_prompts.yaml is not frozen; refusing test narrators {test}")


@functools.cache
def prompts():
    """Takes:
        Nothing.
    Returns:
        The parsed prompt file (a dict with system, task, clusters, judge and so on).
    Purpose:
        Reads configs/expansion_prompts.yaml once and caches it."""
    return yaml.safe_load(PROMPTS.read_text(encoding="utf-8"))


def examples(narrator):
    """Takes:
        narrator: the narrator the prompt is for.
    Returns:
        A dict {cluster: list of example note texts}.
    Purpose:
        Picks example notes per cluster from the dev narrators other than this one, skipping any that repeat the narrator's own notes. Verbatim-linked notes without editorial brackets come first.
    Variables:
        g: the hand-picked notes table.
        pool: candidate example notes.
        t: the text of one candidate.
        k: how many examples to keep per cluster.
        c: a cluster name.
        part: the candidates of one cluster."""
    g = gold()
    pool = g[g["narrator"].isin(DEV) & (g["narrator"] != narrator)].copy()
    pool["text"] = pool["note_text"].str.strip().str.strip('"').str.strip()
    pool = pool[[leak(t, narrator) is None for t in pool["text"]]]
    pool["order"] = list(zip(pool["text"].str.contains(r"\[", regex=True), pool["method"] != "exact", pool["sheet_row"]))
    pool = pool.sort_values("order")
    k = prompts()["examples_per_cluster"]
    return {c: part["text"].head(k).tolist() for c, part in pool.groupby("cluster")}


def cluster_block(clusters, narrator):
    """Takes:
        clusters: the cluster names to describe.
        narrator: the narrator the prompt is for (examples avoid their notes).
    Returns:
        One string with a line per cluster definition, each followed by its example notes.
    Purpose:
        Builds the cluster list that is put into the task prompt.
    Variables:
        defs: cluster name to definition text.
        ex: cluster name to example notes.
        lines: the output lines.
        c: a cluster name.
        e: one example note."""
    defs, ex = prompts()["clusters"], examples(narrator)
    lines = []
    for c in clusters:
        lines.append(f"- {c}: {defs[c]}")
        lines += [f'    Noted from another interview: "{e}"' for e in ex.get(c, [])]
    return "\n".join(lines)


def schema(clusters):
    """Takes:
        clusters: the allowed cluster names.
    Returns:
        A JSON schema dict: an object with a list "details" of items with a quote and a cluster from the allowed names.
    Purpose:
        Defines the answer format the model must follow.
    Variables:
        item: the schema of one detail."""
    item = {"type": "object", "additionalProperties": False, "required": ["quote", "cluster"],
            "properties": {"quote": {"type": "string"}, "cluster": {"type": "string", "enum": list(clusters)}}}
    return {"type": "object", "additionalProperties": False, "required": ["details"],
            "properties": {"details": {"type": "array", "items": item}}}


def request_id(req):
    """Takes:
        req: a request dict.
    Returns:
        A 16-character hex string.
    Purpose:
        Gives a stable id built from everything that decides a response: model, prompts, schema and sample index.
    Variables:
        k: a key of the request that goes into the hash.
        blob: the JSON text that is hashed."""
    blob = json.dumps({k: req[k] for k in ("model", "system", "transcript", "task", "schema", "sample")},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def extraction_requests(pipeline, narrator, model, sample=0):
    """Takes:
        pipeline: "P0" or another pipeline name.
        narrator: the narrator's name.
        model: the model entry from the config (alias, provider, id, settings), so a changed model never reuses cached responses.
        sample: the sample index (default 0).
    Returns:
        A list of request dicts, each with an id.
    Purpose:
        P0 makes one request covering every cluster; P1, and each model's runs in P2, make one request per cluster group. Every request uses the all-cluster schema: the schema precedes the transcript in the prompt, so a narrator's requests share the cached transcript.
    Errors:
        check_leakage raises ValueError if a prompt contains the narrator's own note; this stops the run.
    Variables:
        p: the parsed prompt file.
        groups: cluster groups to send, as {name: clusters}.
        reqs: the output requests.
        req: one request before its id is added."""
    p = prompts()
    groups = {"all": CLUSTERS} if pipeline == "P0" else GROUPS
    reqs = []
    for group, clusters in groups.items():
        req = dict(pipeline=pipeline, narrator=narrator, group=group, clusters=list(clusters), sample=sample,
                   model=model, system=p["system"], transcript=f"<transcript>\n{transcript(narrator)[0]}</transcript>",
                   task=p["task"].format(clusters=cluster_block(clusters, narrator)), schema=schema(CLUSTERS))
        check_leakage(req)
        reqs.append(dict(req, id=request_id(req)))
    return reqs


def narrators(names):
    """Takes:
        names: a list with one of "dev", "test", "candidates", or explicit narrator names.
    Returns:
        A list of narrator names.
    Purpose:
        Expands a narrator selection. "dev" is the dev narrators; "test" is the other gold narrators; "candidates" is the expansion (manifest status exactly "candidate", so joint interviews and unconfirmed identity groups are left out); anything else is returned unchanged.
    Variables:
        n: a narrator name.
        m: the manifest table."""
    if names == ["dev"]:
        return list(DEV)
    if names == ["test"]:
        return [n for n in sorted(gold()["narrator"].unique()) if n not in DEV]
    if names == ["candidates"]:
        m = read_csv_exact(TDIR / "manifest.csv")
        return sorted(m.loc[m["status"] == "candidate", "narrator"])
    return names


def pipeline_requests(cfg, pipeline, alias, names, samples):
    """Takes:
        cfg: the expansion config (configs/expansion.yaml) as a dict.
        pipeline: the pipeline name.
        alias: a key of the config's models.
        names: the narrator names.
        samples: how many samples per narrator.
    Returns:
        A list of all request dicts for the run.
    Purpose:
        Builds every request of a pipeline run for one model, after the freeze check.
    Errors:
        check_frozen raises PermissionError if test narrators are asked for before the prompt file is frozen; this stops the run.
    Variables:
        model: the config entry for this model plus its alias.
        r: one request.
        n: a narrator name.
        s: a sample index."""
    check_frozen(names, cfg["frozen_prompts_sha256"])
    model = dict(cfg["models"][alias], alias=alias)
    return [r for n in names for s in range(samples) for r in extraction_requests(pipeline, n, model, sample=s)]


def picks(requests, responses, narrator_only=False):
    """Takes:
        requests: the request dicts that were run.
        responses: the parsed response dicts, each with an id and "parsed".
        narrator_only: if True, apply the narrator-turn gate.
    Returns:
        A tuple (kept, dropped) of DataFrames with the same columns.
    Purpose:
        Turns responses into verbatim-gated picks. The score is 1 - rank / n within each response, so each cluster group's list starts at 1 (P1's equal recall pressure). The narrator-turn gate keeps a pick only inside one of the narrator's own turns and without a page header, and its quote becomes the exact transcript text. A dropped row has start = -1 when its quote is not verbatim, and when only the gate dropped it, start and end are the in-turn match if one exists, else the quote's first span.
    Variables:
        by_id: responses keyed by request id.
        r: one response, in the comprehension that builds by_id.
        kept: rows that passed.
        dropped: rows that failed.
        req: one request.
        details: the picks listed in the response for this request.
        rank: position of a pick in the response.
        d: one pick (quote and cluster).
        quote: the pick's text.
        span: the span used to decide keeping, or None to drop.
        where: the span stored in the row.
        inside: the span of the quote inside the narrator's turns.
        row: one output row.
        cols: the output column names."""
    by_id = {r["id"]: r for r in responses}
    kept, dropped = [], []
    for req in requests:
        narrator = req["narrator"]
        details = ((by_id.get(req["id"]) or {}).get("parsed") or {}).get("details", [])
        for rank, d in enumerate(details):
            quote = d["quote"]
            span = where = locate(quote, narrator)
            if span and narrator_only:
                inside = locate(quote, narrator, narrator_only=True)
                if inside:
                    where, quote = inside, transcript(narrator)[0][inside[0]:inside[1]]
                span = inside if inside and not PAGE_HEADER.search(quote) else None
            row = dict(pipeline=req["pipeline"], model=req["model"]["alias"], sample=req["sample"],
                       narrator=narrator, group=req["group"], cluster=d["cluster"], quote=quote,
                       score=1 - rank / len(details), start=where[0] if where else -1, end=where[1] if where else -1,
                       request=req["id"])
            (kept if span else dropped).append(row)
    cols = ["pipeline", "model", "sample", "narrator", "group", "cluster", "quote", "score", "start", "end", "request"]
    return dedupe(pd.DataFrame(kept, columns=cols)), pd.DataFrame(dropped, columns=cols)


def gate(df):
    """Takes:
        df: picks that already have start and end spans.
    Returns:
        A tuple (kept, dropped) of DataFrames with fresh indexes.
    Purpose:
        Applies the narrator-turn gate to picks from P2-P5 merge or add-sentences steps. A pick is kept only inside the narrator's own speech, with whole words and no page header; its quote becomes the exact transcript text.
    Variables:
        text: the transcript text of each pick's span.
        ok: True for each pick that passes.
        n: narrator name.
        s: span start.
        e: span end.
        t: span text.
        out: the picks with their quotes replaced by the transcript text."""
    text = [transcript(n)[0][s:e] for n, s, e in zip(df["narrator"], df["start"], df["end"])]
    ok = pd.Series([in_narrator_turn(n, s, e) and whole_words(transcript(n)[0], s, e) and not PAGE_HEADER.search(t)
                    for n, s, e, t in zip(df["narrator"], df["start"], df["end"], text)], index=df.index, dtype=bool)
    out = df.assign(quote=text)  # a boolean mask keeps the columns even when there are no rows
    return out.loc[ok].reset_index(drop=True), df.loc[~ok].reset_index(drop=True)


def same_span(a, b, frac=0.5):
    """Takes:
        a: first (start, end) span.
        b: second (start, end) span.
        frac: the share of the shorter span that must overlap (default 0.5).
    Returns:
        True if the spans overlap by at least frac of the shorter one.
    Purpose:
        Decides whether two spans count as the same passage."""
    return overlap(a, b) >= frac * min(a[1] - a[0], b[1] - b[0])


def dedupe(df):
    """Takes:
        df: picks with model, sample, narrator, score, start and end.
    Returns:
        A DataFrame with fresh index and one pick per same span in each run.
    Purpose:
        Within each run (model, sample, narrator), keeps the higher-scored of two picks of the same span.
    Variables:
        keep: the row labels to keep.
        run: the picks of one run.
        spans: spans already kept in this run.
        i: row label.
        r: one pick row.
        s: a kept span.
        _: the group key, not used."""
    keep = []
    for _, run in df.sort_values("score", ascending=False, kind="stable").groupby(["model", "sample", "narrator"]):
        spans = []
        for i, r in run.iterrows():
            if not any(same_span((r["start"], r["end"]), s) for s in spans):
                spans.append((r["start"], r["end"]))
                keep.append(i)
    return df.loc[sorted(keep)].reset_index(drop=True)


def vote(df, min_models=None):
    """Takes:
        df: picks from several models and samples.
        min_models: how many models must pick a span for it to be accepted (default: every model).
    Returns:
        A DataFrame with one row per narrator span: narrator, start, end, quote, cluster, score, sample, models, accepted.
    Purpose:
        Merges overlapping picks across models and samples. score is the share of the (model, sample) runs that picked the span; accepted means at least min_models models picked it (default every model, P2's agreement rule; 1 for unions). The cluster is the most common one among the supporting picks.
    Variables:
        runs: the number of (model, sample) runs.
        models: the number of models.
        out: the output rows.
        part: the picks of one narrator.
        groups: groups of picks that share a span.
        r: one pick row.
        g: one group of picks.
        need: the model count required for acceptance.
        hits: the picks of one group as a table.
        support: the share of runs that picked the group's span.
        _: the group key, not used."""
    runs = len(df[["model", "sample"]].drop_duplicates())  # every run covers every narrator, even with no picks
    models = df["model"].nunique()
    out = []
    for narrator, part in df.sort_values("score", ascending=False, kind="stable").groupby("narrator"):
        groups = []
        for _, r in part.iterrows():
            g = next((g for g in groups if same_span((r["start"], r["end"]), g["span"])), None)
            if g is None:
                groups.append(g := dict(span=(r["start"], r["end"]), quote=r["quote"], rows=[]))
            g["rows"].append(r)
        need = models if min_models is None else min_models
        for g in groups:
            hits = pd.DataFrame(g["rows"])
            support = len(hits[["model", "sample"]].drop_duplicates()) / runs
            out.append(dict(narrator=narrator, start=g["span"][0], end=g["span"][1], quote=g["quote"],
                            cluster=hits["cluster"].mode().iat[0], score=support, sample=0,
                            models=",".join(sorted(set(hits["model"]))), accepted=hits["model"].nunique() >= need))
    return pd.DataFrame(out)


def merge(frames, span_from, cluster_from):
    """Takes:
        frames: picks of each run, as {run: picks}.
        span_from: the run whose spans are all kept (P5, whose spans match the team's linked passages best).
        cluster_from: the run that gives clusters and extra spans (P0, whose clusters agree best with the team's).
    Returns:
        A DataFrame with columns narrator, start, end, quote, cluster, request, sample, score, found_by.
    Purpose:
        Builds P6, the final expansion set (docs/data_expansion.md, section 8): every span of span_from, plus each span of cluster_from that overlaps none of them (same_span). A span_from span overlapped by cluster_from picks takes the cluster and request of the one it overlaps most. score is how many of the two runs found the span plus the best of their scores, so spans both found rank first; found_by lists the runs. No span of either run is dropped, and no two output spans are the same span.
    Variables:
        spans: picks of span_from.
        labels: picks of cluster_from.
        rows: the output rows.
        mine: span_from picks of one narrator.
        theirs: cluster_from picks of that narrator.
        used: indexes of cluster_from picks that matched a span.
        r: a span_from pick.
        i: index of a cluster_from pick.
        o: a cluster_from pick.
        hits: matching cluster_from picks as (overlap, index, pick).
        h: one such triple.
        best: the matching pick with the most overlap, or None.
        request: the request id to store, or None.
        _: an unused part of a tuple or row label."""
    spans, labels = frames[span_from], frames[cluster_from]
    rows = []
    for narrator in sorted(set(spans["narrator"]) | set(labels["narrator"])):
        mine, theirs = spans[spans["narrator"] == narrator], labels[labels["narrator"] == narrator]
        used = set()
        for _, r in mine.iterrows():
            hits = [(overlap((r["start"], r["end"]), (o["start"], o["end"])), i, o) for i, o in theirs.iterrows()
                    if same_span((r["start"], r["end"]), (o["start"], o["end"]))]
            best = max(hits, key=lambda h: (h[0], h[2]["score"])) if hits else None
            used |= {i for _, i, _ in hits}
            request = best[2].get("request") if best else None
            rows.append(dict(narrator=narrator, start=int(r["start"]), end=int(r["end"]), quote=r["quote"],
                             cluster=best[2]["cluster"] if best else r["cluster"],
                             request="" if request is None or pd.isna(request) else request, sample=0,
                             score=(2 if best else 1) + max([r["score"]] + [o["score"] for _, _, o in hits]),
                             found_by=",".join(sorted({span_from, cluster_from})) if best else span_from))
        for i, o in theirs.iterrows():
            if i not in used:
                request = o.get("request")
                rows.append(dict(narrator=narrator, start=int(o["start"]), end=int(o["end"]), quote=o["quote"],
                                 cluster=o["cluster"], request="" if request is None or pd.isna(request) else request,
                                 sample=0, score=1 + o["score"], found_by=cluster_from))
    return pd.DataFrame(rows, columns=["narrator", "start", "end", "quote", "cluster", "request", "sample", "score",
                                       "found_by"])


JUDGE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["same_fact"],
                "properties": {"same_fact": {"type": "boolean"}}}


def passage(narrator, start, end, width=300):
    """Takes:
        narrator: the narrator's name.
        start: start of the quote.
        end: end of the quote.
        width: how many characters of context to show on each side (default 300).
    Returns:
        A string: the transcript around the quote with the quote marked by double square brackets.
    Purpose:
        Shows the quote in context for the judge.
    Variables:
        text: the raw transcript."""
    text = transcript(narrator)[0]
    return f"{text[max(0, start - width):start]}[[{text[start:end]}]]{text[end:end + width]}"


def judge_request(narrator, start, end, sheet_row, note, model):
    """Takes:
        narrator: the narrator's name.
        start: start of the quote.
        end: end of the quote.
        sheet_row: the row of the hand-picked note being compared.
        note: the note text.
        model: the model config entry.
    Returns:
        A request dict with an id.
    Purpose:
        Builds one semantic-match question: does the quote at (start, end) state the same fact as the note?
    Variables:
        p: the judge part of the prompt file.
        req: the request before its id is added."""
    p = prompts()["judge"]
    start, end, sheet_row = int(start), int(end), int(sheet_row)
    req = dict(pipeline="judge", narrator=narrator, start=start, end=end, sheet_row=sheet_row, sample=0, model=model,
               system=p["system"], transcript="", schema=JUDGE_SCHEMA,
               task=p["task"].format(note=note, passage=passage(narrator, start, end)))
    return dict(req, id=request_id(req))

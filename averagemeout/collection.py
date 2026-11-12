"""Data-expansion pipelines: model requests, the verbatim-quote gate, leakage and freeze checks, and voting."""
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
    """(text, folded, index) of a narrator's transcript; see transcripts.fold_with_map."""
    text = (TDIR / "text" / f"{T.slug(narrator)}.txt").read_text(encoding="utf-8")
    return (text, *T.fold_with_map(text))


@functools.cache
def narrator_turns(narrator):
    """(start, end) of the narrator's own speech: each turn with role "narrator" in data/transcripts/turns/<slug>.csv,
    cut where another speaker's label sits inside it (the PDF text sometimes runs a reply into the narrator's line,
    e.g. "...the Verrazano- Jones-Williams: Oh my god.")."""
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
    return any(s <= start and end <= e for s, e in narrator_turns(narrator))


PAGE_HEADER = re.compile(r"NYC\s*TOHP")  # a page's running header ("NYC TOHP Transcript #001: ...", "NYC TOHP# 232: ...")


def word_char(c):
    return c.isalpha() or c.isdigit() or c in "'’"


def whole_words(text, start, end):
    """The span (start, end) of `text` does not cut through a word at either end."""
    return not ((start > 0 and word_char(text[start - 1]) and word_char(text[start])) or
                (end < len(text) and word_char(text[end - 1]) and word_char(text[end])))


def locate(quote, narrator, narrator_only=False):
    """(start, end) in the transcript of the first verbatim occurrence of `quote` after folding; None if absent.
    With narrator_only, the first occurrence that lies inside one of the narrator's own turns and cuts no word (so
    "I am a man" is not found in "I am a manager")."""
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
    """Characters shared by two (start, end) spans."""
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


@functools.cache
def gold(exp=EXP):
    """Hand-picked notes with source spans; decisions in link_review.csv override the automatic links.

    status: linked (automatic), confirmed or corrected (reviewed), unlinked (reviewed, no source span; start = end = -1)
    or provisional (flagged for review and not yet reviewed).
    """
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
    return re.findall(r"[a-z0-9']+", T.fold_with_map(text)[0])


@functools.cache
def _note_grams(narrator, n):
    notes = load_notes()
    grams = set()
    for note in notes.loc[notes["speaker_name"] == narrator, "note_text"]:
        w = words(note)
        grams |= {tuple(w)} if len(w) < n else {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
    return frozenset(g for g in grams if g)


def leak(text, narrator, n=6):
    """The first run of words from `narrator`'s own notes found in `text` (n words, or a whole shorter note), else None."""
    hay = f" {' '.join(words(text))} "
    return next((" ".join(g) for g in _note_grams(narrator, n) if f" {' '.join(g)} " in hay), None)


def check_leakage(req):
    hit = leak(req["system"] + "\n" + req["task"], req["narrator"])
    if hit:
        raise ValueError(f"{req['narrator']}'s own note appears in the prompt: {hit!r}")


def check_frozen(narrators, frozen_sha256):
    """Test narrators run only once the prompt file matches the hash frozen in configs/expansion.yaml."""
    test = sorted(set(narrators) - set(DEV))
    if test and file_sha256(PROMPTS) != frozen_sha256:
        raise PermissionError(f"configs/expansion_prompts.yaml is not frozen; refusing test narrators {test}")


@functools.cache
def prompts():
    return yaml.safe_load(PROMPTS.read_text(encoding="utf-8"))


def examples(narrator):
    """Example notes per cluster from the dev narrators other than `narrator`, skipping any that repeat its own notes.

    Verbatim-linked notes without editorial brackets come first.
    """
    g = gold()
    pool = g[g["narrator"].isin(DEV) & (g["narrator"] != narrator)].copy()
    pool["text"] = pool["note_text"].str.strip().str.strip('"').str.strip()
    pool = pool[[leak(t, narrator) is None for t in pool["text"]]]
    pool["order"] = list(zip(pool["text"].str.contains(r"\[", regex=True), pool["method"] != "exact", pool["sheet_row"]))
    pool = pool.sort_values("order")
    k = prompts()["examples_per_cluster"]
    return {c: part["text"].head(k).tolist() for c, part in pool.groupby("cluster")}


def cluster_block(clusters, narrator):
    defs, ex = prompts()["clusters"], examples(narrator)
    lines = []
    for c in clusters:
        lines.append(f"- {c}: {defs[c]}")
        lines += [f'    Noted from another interview: "{e}"' for e in ex.get(c, [])]
    return "\n".join(lines)


def schema(clusters):
    item = {"type": "object", "additionalProperties": False, "required": ["quote", "cluster"],
            "properties": {"quote": {"type": "string"}, "cluster": {"type": "string", "enum": list(clusters)}}}
    return {"type": "object", "additionalProperties": False, "required": ["details"],
            "properties": {"details": {"type": "array", "items": item}}}


def request_id(req):
    """Stable id of everything that determines a response: model, prompts, schema and sample index."""
    blob = json.dumps({k: req[k] for k in ("model", "system", "transcript", "task", "schema", "sample")},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def extraction_requests(pipeline, narrator, model, sample=0):
    """P0: one request covering every cluster. P1, and each model's runs in P2: one request per cluster group.

    Every request uses the all-cluster schema: the schema precedes the transcript in the prompt, so one schema lets a
    narrator's requests share the cached transcript. `model` is the config entry (alias, provider, id, settings), so a
    changed model never reuses cached responses.
    """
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
    """'dev', 'test' (the other gold narrators), 'candidates' (the expansion: manifest status exactly "candidate", so
    joint interviews and unconfirmed identity groups are left out) or explicit narrator names."""
    if names == ["dev"]:
        return list(DEV)
    if names == ["test"]:
        return [n for n in sorted(gold()["narrator"].unique()) if n not in DEV]
    if names == ["candidates"]:
        m = read_csv_exact(TDIR / "manifest.csv")
        return sorted(m.loc[m["status"] == "candidate", "narrator"])
    return names


def pipeline_requests(cfg, pipeline, alias, names, samples):
    """All requests of a pipeline run for one model (a key of configs/expansion.yaml models), after the freeze check."""
    check_frozen(names, cfg["frozen_prompts_sha256"])
    model = dict(cfg["models"][alias], alias=alias)
    return [r for n in names for s in range(samples) for r in extraction_requests(pipeline, n, model, sample=s)]


def picks(requests, responses, narrator_only=False):
    """Verbatim-gated picks from parsed responses, as (kept, dropped) DataFrames.

    score = 1 - rank / n within each response, so each cluster group's list starts at 1 (P1's equal recall pressure).
    narrator_only is the expansion's narrator-turn gate: a pick is kept only inside one of the narrator's own turns and
    without a page header, and its quote becomes the exact transcript text. A dropped row has start = -1 when its quote
    is not verbatim, and the quote's first span when only the gate dropped it.
    """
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
    """The narrator-turn gate for picks that already have spans (P2-P5 merge or add sentences): (kept, dropped). A pick
    is kept only inside the narrator's own speech and without a page header; its quote becomes the exact transcript."""
    text = [transcript(n)[0][s:e] for n, s, e in zip(df["narrator"], df["start"], df["end"])]
    ok = pd.Series([in_narrator_turn(n, s, e) and whole_words(transcript(n)[0], s, e) and not PAGE_HEADER.search(t)
                    for n, s, e, t in zip(df["narrator"], df["start"], df["end"], text)], index=df.index, dtype=bool)
    out = df.assign(quote=text)  # a boolean mask keeps the columns even when there are no rows
    return out.loc[ok].reset_index(drop=True), df.loc[~ok].reset_index(drop=True)


def same_span(a, b, frac=0.5):
    """Spans overlapping by at least `frac` of the shorter one."""
    return overlap(a, b) >= frac * min(a[1] - a[0], b[1] - b[0])


def dedupe(df):
    """Within each run (model, sample, narrator), keep the higher-scored of two picks of the same span."""
    keep = []
    for _, run in df.sort_values("score", ascending=False, kind="stable").groupby(["model", "sample", "narrator"]):
        spans = []
        for i, r in run.iterrows():
            if not any(same_span((r["start"], r["end"]), s) for s in spans):
                spans.append((r["start"], r["end"]))
                keep.append(i)
    return df.loc[sorted(keep)].reset_index(drop=True)


def vote(df, min_models=None):
    """Merge overlapping picks across models and samples, one row per narrator span.

    support = share of the (model, sample) runs that picked the span; accepted = at least `min_models` models picked
    it (default: every model, P2's agreement rule; 1 for unions). cluster = the most common supporting cluster.
    """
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
    """P6, the final expansion set (docs/data_expansion.md, section 8), from two runs' picks ({run: picks}): every
    span of `span_from` (P5, whose spans match the team's linked passages best), plus each span of `cluster_from` (P0)
    that overlaps none of them (same_span). A span_from span overlapped by cluster_from picks takes the cluster and
    request of the one it overlaps most (P0's clusters agree best with the team's). score = how many of the two runs
    found the span + the best of their scores, so spans both found rank first; found_by lists the runs. No span of
    either run is dropped, and no two output spans are the same span."""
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
    """The quote marked with [[ ]] inside up to `width` characters of transcript on each side."""
    text = transcript(narrator)[0]
    return f"{text[max(0, start - width):start]}[[{text[start:end]}]]{text[end:end + width]}"


def judge_request(narrator, start, end, sheet_row, note, model):
    """One semantic-match question: does the quote at (start, end) state the same fact as the note?"""
    p = prompts()["judge"]
    start, end, sheet_row = int(start), int(end), int(sheet_row)
    req = dict(pipeline="judge", narrator=narrator, start=start, end=end, sheet_row=sheet_row, sample=0, model=model,
               system=p["system"], transcript="", schema=JUDGE_SCHEMA,
               task=p["task"].format(note=note, passage=passage(narrator, start, end)))
    return dict(req, id=request_id(req))

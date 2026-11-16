"""Finds transcript sentences that look like other narrators' notes, using sentence embeddings, for the pipelines P3 and P4.

This belongs to the notes data expansion (silver notes from transcripts). Embeddings are lists of numbers that place
similar sentences close together. P3 retrieves sentences near other narrators' notes and builds a request for a model to
verify them. P4 trains a classifier to re-rank the model's picks. Both are leave-one-narrator-out: a narrator's own notes
are never used. Input is the transcripts and the gold notes; output is candidate tables, requests, and cached
embeddings under outputs/collection/embeddings/.

Names:
    EMBED: the pinned embedding model, as (name, exact revision).
    CACHE: the folder for saved embeddings.
    SENTENCE_END: matches the end of a sentence and the space after it.
    REVIEWED_OR_AGREED: the note statuses that count as a reviewed link to the transcript.
"""
import csv
import functools
import hashlib
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from averagemeout import collection as C
from averagemeout import transcripts as T
from averagemeout.data import OUTPUTS

EMBED = ("sentence-transformers/all-mpnet-base-v2", "e8c3b32edf5434bc2275fc9bab85f82640a19130")
CACHE = OUTPUTS / "collection" / "embeddings"
SENTENCE_END = re.compile(r"[.?!]+[\"”’)]*\s+")
REVIEWED_OR_AGREED = ("linked", "confirmed", "corrected")


@functools.cache
def encoder():
    """Takes:
        Nothing.
    Returns:
        The embedding model, loaded on the CPU once and reused.
    Purpose:
        Loads the pinned sentence embedding model.
    """
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED[0], revision=EMBED[1], device="cpu")


def encode(texts):
    """Takes:
        texts: the strings to embed.
    Returns:
        A 2D array with one unit-length embedding per text.
    Purpose:
        Embeds texts with the pinned model.
    """
    return encoder().encode(list(texts), batch_size=64, normalize_embeddings=True)


@functools.cache
def sentences(narrator):
    """Takes:
        narrator: the narrator whose transcript is split.
    Returns:
        A table of sentence spans with start, end and the speaker role.
    Purpose:
        Splits each speaker turn into sentences, so no span crosses a turn or holds a speaker label.
    Variables:
        text: the full transcript text.
        rows: the sentence rows collected so far.
        t: one speaker turn.
        a: start of the turn.
        e: end of the turn.
        cuts: the positions where sentences start or end.
        x: start of one piece.
        y: end of that piece.
        m: a sentence-end match inside the turn.
    """
    text = C.transcript(narrator)[0]
    rows = []
    for t in csv.DictReader(open(C.TDIR / "turns" / f"{T.slug(narrator)}.csv", encoding="utf-8")):
        a, e = int(t["start"]), int(t["end"])
        cuts = [a] + [a + m.end() for m in SENTENCE_END.finditer(text[a:e])] + [e]
        rows += [dict(start=x, end=x + len(text[x:y].rstrip()), role=t["role"]) for x, y in zip(cuts, cuts[1:])
                 if text[x:y].strip()]
    return pd.DataFrame(rows)


@functools.cache
def vectors(narrator):
    """Takes:
        narrator: the narrator whose sentences are embedded.
    Returns:
        A 2D array with one embedding per sentence of the narrator.
    Purpose:
        Embeds the sentences once and caches them under outputs/collection/embeddings/, named by model revision and spans.
    Variables:
        s: the sentence spans.
        key: a short hash of the model and the spans.
        path: the cache file.
        text: the full transcript text.
        a: start of a sentence.
        e: end of a sentence.
    """
    s = sentences(narrator)
    key = hashlib.sha256(f"{EMBED}{s[['start', 'end']].values.tolist()}".encode()).hexdigest()[:12]
    path = CACHE / f"{T.slug(narrator)}_{key}.npy"
    if not path.exists():
        text = C.transcript(narrator)[0]
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(path, encode(text[a:e] for a, e in zip(s["start"], s["end"])))
    return np.load(path)


def training_notes(narrator):
    """Takes:
        narrator: the narrator to leave out.
    Returns:
        The gold notes of every other narrator.
    Purpose:
        Gives the notes that may be used for this narrator without leaking their own.
    Variables:
        g: the table of all gold notes.
    """
    g = C.gold()
    return g[g["narrator"] != narrator]


def p3_candidates(narrator, per_note=3, keep=80):
    """Takes:
        narrator: the narrator to find candidates for.
        per_note: how many nearest sentences to take for each note.
        keep: how many candidates to keep overall.
    Returns:
        A table of candidate spans with start, end, score (the highest cosine similarity to any note) and cluster
        (that note's cluster), in transcript order.
    Purpose:
        Finds the sentences nearest to other narrators' notes: each note's top few, then the best ones overall.
    Variables:
        notes: the other narrators' notes.
        sims: similarity of every sentence to every note.
        best: sentence index to its best (score, cluster).
        j: note index.
        i: sentence index.
        s: the sentence spans.
        rows: the candidate rows.
        v: a score.
        c: a cluster name.
    """
    notes = training_notes(narrator)
    sims = vectors(narrator) @ encode(notes["note_text"]).T
    best = {}
    for j in range(sims.shape[1]):
        for i in np.argsort(-sims[:, j])[:per_note]:
            if sims[i, j] > best.get(i, (-1.0, ""))[0]:
                best[i] = (float(sims[i, j]), notes["cluster"].iat[j])
    s = sentences(narrator)
    rows = [dict(start=int(s["start"].iat[i]), end=int(s["end"].iat[i]), score=v, cluster=c) for i, (v, c) in best.items()]
    return pd.DataFrame(rows).sort_values("score", ascending=False).head(keep).sort_values("start").reset_index(drop=True)


def p3_request(narrator, model, sample=0):
    """Takes:
        narrator: the narrator the request is for.
        model: the model settings for the request.
        sample: the sample number of the request.
    Returns:
        A request dict with an id.
    Purpose:
        Builds one verification request: the numbered candidate passages, with the transcript as context.
    Errors:
        check_leakage raises ValueError if the prompt, without the passage list, contains the narrator's own note; this stops the run.
    Variables:
        p: the prompt texts.
        text: the full transcript text.
        cands: the candidate spans.
        listing: the numbered passages as one text.
        req: the request without its id.
        i: passage number minus one.
        a: start of a passage.
        e: end of a passage.
    """
    p, text = C.prompts(), C.transcript(narrator)[0]
    cands = p3_candidates(narrator)
    listing = "\n".join(f"{i + 1}. {text[a:e]}" for i, (a, e) in enumerate(zip(cands["start"], cands["end"])))
    req = dict(pipeline="P3", narrator=narrator, group="all", clusters=list(C.CLUSTERS), sample=sample, model=model,
               system=p["system"], transcript=f"<transcript>\n{text}</transcript>", schema=C.schema(C.CLUSTERS),
               task=p["verify"].format(clusters=C.cluster_block(C.CLUSTERS, narrator), passages=listing))
    C.check_leakage(dict(req, task=req["task"].replace(listing, "")))  # passages are transcript text, not notes
    return dict(req, id=C.request_id(req))


def p3_picks(kept, narrator):
    """Takes:
        kept: the verified quotes with start and end.
        narrator: the narrator the quotes are from.
    Returns:
        The quotes with a score column added.
    Purpose:
        Scores each verified quote by the retrieval score of the candidate it overlaps most (0 if none).
    Variables:
        cands: the candidate spans.
        spans: their (start, end) pairs.
        a: start of a quote.
        e: end of a quote.
        s: a candidate span.
        v: that candidate's score.
    """
    cands = p3_candidates(narrator)
    spans = list(zip(cands["start"], cands["end"]))

    def score(a, e):
        """Takes:
            a: start of a quote.
            e: end of the quote.
        Returns:
            The score of the candidate with the largest overlap, or 0.0 if none overlaps.
        Purpose:
            Scores one quote against the candidates.
        Variables:
            hits: pairs of (overlap, candidate score).
            s: a candidate span.
            v: that candidate's score.
        """
        hits = [(C.overlap((a, e), s), v) for s, v in zip(spans, cands["score"])]
        return max(hits)[1] if max(hits)[0] > 0 else 0.0
    return kept.assign(score=[score(a, e) for a, e in zip(kept["start"], kept["end"])])


def p4_classifier(narrator):
    """Takes:
        narrator: the narrator to leave out.
    Returns:
        A fitted logistic regression that scores sentence embeddings.
    Purpose:
        Trains on the other narrators' sentences: a sentence is positive when it and a hand-picked note's linked
        span cover the same text (collection.same_span). Provisional and unlinked links are left out.
    Variables:
        X: the sentence embeddings of all other narrators.
        y: whether each sentence is positive.
        g: the reviewed notes of the other narrators.
        other: another narrator's name.
        notes: that narrator's notes.
        spans: the (start, end) of their linked spans.
        s: that narrator's sentence spans.
        a: start of a sentence.
        e: end of a sentence.
        sp: a linked note span.
    """
    X, y = [], []
    g = training_notes(narrator)
    g = g[g["status"].isin(REVIEWED_OR_AGREED)]
    for other, notes in g.groupby("narrator"):
        spans = list(zip(notes["start"], notes["end"]))
        s = sentences(other)
        X.append(vectors(other))
        y += [any(C.same_span((a, e), sp) for sp in spans) for a, e in zip(s["start"], s["end"])]
    return LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(np.vstack(X), y)


def p4_picks(narrator, model_picks, keep=80, scores=None):
    """Takes:
        narrator: the narrator to pick for.
        model_picks: the model's picks, with narrator, start, end, quote, cluster and model columns.
        keep: how many top-scoring sentences to add.
        scores: optional per-sentence probabilities (start, end, prob) from the fine-tuned selector.
    Returns:
        A de-duplicated table of picks with score, cluster and quote.
    Purpose:
        Takes the classifier's top sentences plus the model's own picks for recall, all ranked by the classifier.
        With scores, a model pick scores as the best sentence it overlaps; without them, logistic regression on
        embeddings scores sentences and picks alike. The cluster is the model's for its picks, and for classifier
        sentences it is the cluster of the most similar training note.
    Variables:
        text: the full transcript text.
        s: the sentence spans.
        mine: the model's picks for this narrator.
        clf: the logistic regression, used when scores is not given.
        pick_scores: the score of each model pick.
        spans: sentence (start, end, score) triples.
        a: start of a span.
        e: end of a span.
        a2: start of a sentence span.
        e2: end of a sentence span.
        p: a score.
        top: the top-scoring sentences.
        notes: the other narrators' notes.
        nearest: the index of the most similar note for each top sentence.
        rows: the output rows.
        j: note index.
        c: a cluster name.
        q: a quote.
        out: the table of rows with narrator, model and pipeline columns added.
    """
    text, s = C.transcript(narrator)[0], sentences(narrator)
    mine = model_picks[model_picks["narrator"] == narrator]
    if scores is None:
        clf = p4_classifier(narrator)
        s = s.assign(score=clf.predict_proba(vectors(narrator))[:, 1])
        pick_scores = clf.predict_proba(encode(mine["quote"]))[:, 1] if len(mine) else []
    else:
        s = s.merge(scores[["start", "end", "prob"]], on=["start", "end"], how="left").rename(columns={"prob": "score"})
        spans = list(zip(s["start"], s["end"], s["score"]))
        pick_scores = [max((p for a2, e2, p in spans if C.overlap((a, e), (a2, e2)) > 0), default=0.0)
                       for a, e in zip(mine["start"], mine["end"])]
    top = s.sort_values("score", ascending=False).head(keep)
    notes = training_notes(narrator)
    nearest = (vectors(narrator)[top.index] @ encode(notes["note_text"]).T).argmax(axis=1)
    rows = [dict(start=int(a), end=int(e), score=float(p), cluster=notes["cluster"].iat[j], quote=text[a:e])
            for a, e, p, j in zip(top["start"], top["end"], top["score"], nearest)]
    rows += [dict(start=int(a), end=int(e), score=float(p), cluster=c, quote=q)
             for a, e, p, c, q in zip(mine["start"], mine["end"], pick_scores, mine["cluster"], mine["quote"])]
    out = pd.DataFrame(rows).assign(narrator=narrator, model=model_picks["model"].iat[0] if len(mine) else "",
                                    sample=0, pipeline="P4", group="all")
    return C.dedupe(out)

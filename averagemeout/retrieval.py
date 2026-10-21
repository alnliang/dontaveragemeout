"""Embedding-based pipelines: P3 (other narrators' notes as retrieval queries, verified by a model) and P4 (a sentence
classifier that re-ranks model picks). Both are leave-one-narrator-out: a narrator's own notes are never used."""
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
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED[0], revision=EMBED[1], device="cpu")


def encode(texts):
    return encoder().encode(list(texts), batch_size=64, normalize_embeddings=True)


@functools.cache
def sentences(narrator):
    """Sentence spans (start, end, role) inside each speaker turn, so no span crosses a turn or holds a label."""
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
    """Sentence embeddings, cached under outputs/collection/embeddings/ by model revision and spans."""
    s = sentences(narrator)
    key = hashlib.sha256(f"{EMBED}{s[['start', 'end']].values.tolist()}".encode()).hexdigest()[:12]
    path = CACHE / f"{T.slug(narrator)}_{key}.npy"
    if not path.exists():
        text = C.transcript(narrator)[0]
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(path, encode(text[a:e] for a, e in zip(s["start"], s["end"])))
    return np.load(path)


def training_notes(narrator):
    g = C.gold()
    return g[g["narrator"] != narrator]


def p3_candidates(narrator, per_note=3, keep=80):
    """The sentences nearest to other narrators' notes: each note's top `per_note`, then the best `keep` overall.

    score = the highest cosine similarity to any note; cluster = that note's cluster.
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
    """One verification request: the numbered candidate passages, with the transcript as context."""
    p, text = C.prompts(), C.transcript(narrator)[0]
    cands = p3_candidates(narrator)
    listing = "\n".join(f"{i + 1}. {text[a:e]}" for i, (a, e) in enumerate(zip(cands["start"], cands["end"])))
    req = dict(pipeline="P3", narrator=narrator, group="all", clusters=list(C.CLUSTERS), sample=sample, model=model,
               system=p["system"], transcript=f"<transcript>\n{text}</transcript>", schema=C.schema(C.CLUSTERS),
               task=p["verify"].format(clusters=C.cluster_block(C.CLUSTERS, narrator), passages=listing))
    C.check_leakage(dict(req, task=req["task"].replace(listing, "")))  # passages are transcript text, not notes
    return dict(req, id=C.request_id(req))


def p3_picks(kept, narrator):
    """Score each verified quote by the retrieval score of the candidate it overlaps most (0 if none)."""
    cands = p3_candidates(narrator)
    spans = list(zip(cands["start"], cands["end"]))

    def score(a, e):
        hits = [(C.overlap((a, e), s), v) for s, v in zip(spans, cands["score"])]
        return max(hits)[1] if max(hits)[0] > 0 else 0.0
    return kept.assign(score=[score(a, e) for a, e in zip(kept["start"], kept["end"])])


def p4_classifier(narrator):
    """Logistic regression on the other narrators' sentences: positive when a sentence and a hand-picked note's
    linked span cover the same text (collection.same_span). Provisional and unlinked links are left out."""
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
    """The classifier's top `keep` sentences plus the model's picks for recall, all ranked by the classifier.

    scores: the fine-tuned selector's per-sentence probabilities (start, end, prob), where a model pick scores as the
    best sentence it overlaps; without them, logistic regression on embeddings scores sentences and picks alike.
    cluster: the model's for its picks; for classifier sentences, the cluster of the most similar training note.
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

"""Link each hand-picked note (Sheet1) to its source span in the narrator's transcript, for the expansion benchmark."""
import csv
import math
import re

from rapidfuzz import fuzz

from averagemeout import transcripts as T
from averagemeout.data import ROOT, load_notes, sheet_row

TDIR, OUT = ROOT / "data" / "transcripts", ROOT / "data" / "expansion" / "gold_links.csv"
EXACT_WINDOW = 600  # max characters between the first and last fragment of an elided quote
EMBED = ("sentence-transformers/all-mpnet-base-v2", "e8c3b32edf5434bc2275fc9bab85f82640a19130")


def fragments(note):
    """Folded pieces of a note, split at ellipses and bracketed editorial insertions."""
    folded, _ = T.fold_with_map(note.strip().strip('"'))
    parts = re.split(r"\.\.\.|\[[^\]]*\]", folded)
    return [p.strip(' "\'.,;:') for p in parts if len(p.strip(' "\'.,;:').split()) >= 2] or [folded.strip(' "\'')]


def exact_span(frags, text):
    starts, pos = [], 0
    for frag in frags:
        i = text.find(frag, pos)
        if i < 0 or (starts and i - starts[0] > EXACT_WINDOW):
            return None
        starts.append(i)
        pos = i + len(frag)
    return starts[0], pos


STOP = set("""a an the and or but so if of to in on at for from with by as is am are was were be been being i i'm me my
mine we our you your it it's its they them their he she his her this that these those there here um uh like yeah okay
oh just really very kind sort do did does done have has had not no yes what which who when where how why""".split())


def words(s):
    return [w for w in re.findall(r"[a-z0-9']+", s) if w not in STOP]


def windows(folded):
    """Sentence-level windows (single sentences and adjacent pairs) as (start, end) folded offsets."""
    bounds = [0] + [m.end() for m in re.finditer(r"[.?!]\s+|\n\n", folded)] + [len(folded)]
    sents = [(a, b) for a, b in zip(bounds, bounds[1:]) if b > a]
    return sents + [(a[0], b[1]) for a, b in zip(sents, sents[1:])]


def bm25_best(query, folded, wins, k1=1.2, b=0.75):
    """Best-scoring window for the query's content words; returns ((start, end), score, margin over the runner-up)."""
    toks = [words(folded[a:e]) for a, e in wins]
    n, avg = len(toks), sum(map(len, toks)) / len(toks)
    df = {}
    for t in toks:
        for w in set(t):
            df[w] = df.get(w, 0) + 1
    q = set(words(query))
    scores = []
    for (a, e), t in zip(wins, toks):
        s = 0.0
        for w in q & set(t):
            idf = max(0.0, math.log((n - df[w] + 0.5) / (df[w] + 0.5) + 1))
            f = t.count(w)
            s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(t) / avg))
        scores.append(s)
    order = sorted(range(n), key=lambda i: -scores[i])
    best = order[0]
    return wins[best], scores[best], scores[best] - (scores[order[1]] if n > 1 else 0.0)


def overlaps(x, y):
    return x[0] < y[1] and y[0] < x[1]


def candidates(note, folded, wins):
    """The exact span, or else the character-alignment and word-retrieval candidates (folded offsets)."""
    frags = fragments(note)
    span = exact_span(frags, folded)
    if span:
        return span, None, None, 100.0, " ".join(frags)
    q = " ".join(frags)
    a = fuzz.partial_ratio_alignment(q, folded)
    win, _, _ = bm25_best(q, folded, wins)
    return None, (a.dest_start, a.dest_end), win, round(a.score, 1), q


def vote(char, words_win, emb_win):
    """Keep a span that two of the three methods point to; with no agreement, return the embedding pick for review."""
    if overlaps(char, words_win):
        third = overlaps(char, emb_win) or overlaps(words_win, emb_win)
        return char, "char+words" + ("+embedding" if third else ""), False
    if overlaps(char, emb_win):
        return char, "char+embedding", False
    if overlaps(words_win, emb_win):
        return words_win, "words+embedding", False
    return emb_win, "embedding only", True


def main():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED[0], revision=EMBED[1], device="cpu")
    notes = load_notes()
    cache, rows = {}, []
    for row_number, (_, note) in zip(sheet_row(notes), notes.iterrows()):
        sid = T.slug(note["speaker_name"])
        if sid not in cache:
            text = (TDIR / "text" / f"{sid}.txt").read_text(encoding="utf-8")
            turns = list(csv.DictReader(open(TDIR / "turns" / f"{sid}.csv", encoding="utf-8")))
            folded, index = T.fold_with_map(text)
            wins = windows(folded)
            embs = model.encode([folded[a:e] for a, e in wins], batch_size=64, normalize_embeddings=True)
            cache[sid] = (text, folded, index, wins, embs, turns)
        text, folded, index, wins, embs, turns = cache[sid]
        exact, char, words_win, score, query = candidates(note["note_text"], folded, wins)
        if exact:
            span, method, review = exact, "exact", False
        else:
            emb_win = wins[int((embs @ model.encode(query, normalize_embeddings=True)).argmax())]
            span, method, review = vote(char, words_win, emb_win)
        start, end = index[span[0]], index[max(span[1] - 1, span[0])] + 1
        role = next((t["role"] for t in turns if int(t["start"]) <= start < int(t["end"]) + 2), "")
        rows.append(dict(sheet_row=int(row_number), narrator=note["speaker_name"], cluster=note["cluster"],
                         note_text=note["note_text"], method=method, char_score=score, start=start, end=end,
                         source_text=text[start:end], turn_role=role, needs_review=review))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    counts = {}
    for r in rows:
        counts[r["method"]] = counts.get(r["method"], 0) + 1
    print(f"{len(rows)} notes: {counts}; needs review {sum(r['needs_review'] for r in rows)}; "
          f"in interviewer turns {sum(r['turn_role'] == 'interviewer' for r in rows)}")


if __name__ == "__main__":
    main()

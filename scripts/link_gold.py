"""Link each hand-picked note (Sheet1) to its source span in the narrator's transcript, for the expansion benchmark.

This belongs to the notes data expansion (silver notes from transcripts). It reads the hand-picked notes and the saved transcripts and turn tables under data/transcripts. It finds each note's exact text when possible, and otherwise votes between three matchers (character alignment, word retrieval and sentence embeddings, which are number vectors for meaning). Texts are compared in folded form (lower case, with quotes, dashes, ellipses and spaces made uniform), and the folded positions are mapped back to the original transcript. It writes data/expansion/gold_links.csv with the span, the method used and a needs_review flag.

Names:
    TDIR: folder of saved transcripts.
    OUT: path of the links file written.
    EXACT_WINDOW: most characters allowed between the first and last piece of a quote with gaps.
    EMBED: name and fixed revision of the embedding model.
    STOP: common words ignored when matching by words.
"""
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
    """Takes:
        note: str, a hand-picked note.
    Returns:
        list of str: the folded text pieces of the note.
    Purpose:
        Splits a note at ellipses and bracketed editorial insertions, so each piece can be found in the transcript.
    Variables:
        folded: the note text in folded form.
        _: the position map, unused here.
        parts: pieces before cleaning.
        p: one piece.
    """
    folded, _ = T.fold_with_map(note.strip().strip('"'))
    parts = re.split(r"\.\.\.|\[[^\]]*\]", folded)
    return [p.strip(' "\'.,;:') for p in parts if len(p.strip(' "\'.,;:').split()) >= 2] or [folded.strip(' "\'')]


def exact_span(frags, text):
    """Takes:
        frags: list of str, the note pieces.
        text: str, the folded transcript.
    Returns:
        tuple (start, end) of folded offsets, or None.
    Purpose:
        Finds all pieces in order within EXACT_WINDOW characters.
    Variables:
        starts: where each piece was found.
        pos: where to search next.
        frag: one piece.
        i: found position.
    """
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
    """Takes:
        s: str, some text.
    Returns:
        list of str: lowercase words without the common stop words.
    Purpose:
        Reduces text to its content words for word matching.
    Variables:
        w: one word.
    """
    return [w for w in re.findall(r"[a-z0-9']+", s) if w not in STOP]


def windows(folded):
    """Takes:
        folded: str, the folded transcript.
    Returns:
        list of (start, end): single sentences and adjacent sentence pairs.
    Purpose:
        Cuts the transcript into windows that a note could come from.
    Variables:
        bounds: sentence boundary offsets.
        sents: single-sentence spans.
        a: start of a span.
        b: end of a span.
        m: one boundary match.
    """
    bounds = [0] + [m.end() for m in re.finditer(r"[.?!]\s+|\n\n", folded)] + [len(folded)]
    sents = [(a, b) for a, b in zip(bounds, bounds[1:]) if b > a]
    return sents + [(a[0], b[1]) for a, b in zip(sents, sents[1:])]


def bm25_best(query, folded, wins, k1=1.2, b=0.75):
    """Takes:
        query: str, the note text.
        folded: str, the folded transcript.
        wins: list of (start, end) windows.
        k1: float, BM25 term-frequency setting.
        b: float, BM25 length setting.
    Returns:
        tuple (window, score, margin over the runner-up).
    Purpose:
        Scores each window by BM25, a word-overlap ranking, and returns the best one.
    Variables:
        toks: content words of each window.
        n: number of windows.
        avg: mean window length in words.
        df: number of windows holding each word.
        t: words of one window.
        w: one word.
        q: set of query words.
        scores: score per window.
        a: window start.
        e: window end.
        s: running score.
        f: count of a word in the window.
        idf: rarity weight of a word.
        order: window indices from best to worst.
        best: index of the best window.
        i: window index.
    """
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
    """Takes:
        x: (start, end) span.
        y: (start, end) span.
    Returns:
        bool: true when the spans share any characters.
    Purpose:
        Tests whether two spans overlap.
    """
    return x[0] < y[1] and y[0] < x[1]


def candidates(note, folded, wins):
    """Takes:
        note: str, a hand-picked note.
        folded: str, the folded transcript.
        wins: list of windows.
    Returns:
        tuple (exact span or None, character span, word window, score, query).
    Purpose:
        Returns the exact span if found, else the character-alignment and word-retrieval candidates.
    Variables:
        frags: note pieces.
        span: exact span or None.
        q: the pieces joined as one query.
        a: the fuzzy alignment result.
        win: best word-retrieval window.
        _: ignored values.
    """
    frags = fragments(note)
    span = exact_span(frags, folded)
    if span:
        return span, None, None, 100.0, " ".join(frags)
    q = " ".join(frags)
    a = fuzz.partial_ratio_alignment(q, folded)
    win, _, _ = bm25_best(q, folded, wins)
    return None, (a.dest_start, a.dest_end), win, round(a.score, 1), q


def vote(char, words_win, emb_win):
    """Takes:
        char: span from character alignment.
        words_win: span from word retrieval.
        emb_win: span from embeddings.
    Returns:
        tuple (span, method name, needs_review bool).
    Purpose:
        Keeps a span that two of the three methods agree on; with no agreement it returns the embedding pick flagged for review.
    Variables:
        third: whether a third method also agrees.
    """
    if overlaps(char, words_win):
        third = overlaps(char, emb_win) or overlaps(words_win, emb_win)
        return char, "char+words" + ("+embedding" if third else ""), False
    if overlaps(char, emb_win):
        return char, "char+embedding", False
    if overlaps(words_win, emb_win):
        return words_win, "words+embedding", False
    return emb_win, "embedding only", True


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing.
    Purpose:
        Links every note to a transcript span and writes data/expansion/gold_links.csv with a summary line.
    Variables:
        model: the embedding model.
        notes: the hand-picked notes.
        cache: per-narrator transcript data.
        rows: output rows.
        row_number: sheet row of a note.
        _: row index, unused.
        note: one note row.
        sid: narrator id.
        text: raw transcript.
        turns: turn table rows.
        folded: folded transcript.
        index: map from folded to raw offsets.
        wins: sentence windows.
        embs: window embeddings.
        exact: exact span or None.
        char: character-alignment span.
        words_win: word-retrieval window.
        score: character match score.
        query: note pieces joined.
        span: chosen span.
        method: how the span was found.
        review: needs-review flag.
        emb_win: best embedding window.
        start: raw start offset.
        end: raw end offset.
        role: speaker role at the span.
        t: one turn.
        f: output file.
        w: CSV writer.
        counts: rows per method.
        r: one output row.
        a: start of a window in a comprehension.
        e: end of a window in a comprehension.
    """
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

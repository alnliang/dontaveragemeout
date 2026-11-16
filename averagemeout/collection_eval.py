"""Scoring functions that compare candidate picks with the hand-picked notes, for the notes data expansion (silver notes from transcripts).
It measures recall (the share of notes the picks find) and precision (the share of picks that match a note), by strict span overlap and by the judge's same-fact answers, plus cluster agreement, bias in the picks, run stability, and how sure each average is across narrators.
It is shared code used by scripts/evaluate_collection.py and scripts/judge_collection.py (docs/data_expansion.md, section 5).
Input: tables of picks and of hand-picked notes with spans. Output: DataFrames, dicts and numbers; it writes no files."""
import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from averagemeout.collection import overlap, same_span


def capped(picks, gold, mult):
    """Takes:
        picks: a table of picks with narrator and score columns.
        gold: the hand-picked notes table.
        mult: the cap multiple.
    Returns:
        The rows of picks that rank in each narrator's top mult times that narrator's note count.
    Purpose:
        Keeps each narrator's highest-scored picks, at most mult x that narrator's note count.
    Variables:
        n: the note count of each narrator.
        rank: the score rank of each pick within its narrator."""
    n = gold.groupby("narrator").size()
    rank = picks.groupby("narrator")["score"].rank(method="first", ascending=False)
    return picks[rank <= picks["narrator"].map(n).fillna(0) * mult]


def matches(picks, gold, judged=frozenset(), frac=0.5):
    """Takes:
        picks: a table of picks.
        gold: the hand-picked notes table.
        judged: a set of (narrator, start, end, sheet_row) keys that the judge said state the same fact.
        frac: the share of the note's span a pick must cover (default 0.5).
    Returns:
        A dict {"strict": set, "semantic": set} of (pick index, note sheet_row) pairs; semantic includes strict.
    Purpose:
        Finds which picks match which notes: strict when the pick covers at least frac of the note's linked span, semantic when a judge also said they state the same fact.
    Variables:
        strict: strict pairs found.
        semantic: semantic pairs found.
        notes: the notes of each narrator.
        k: a narrator name.
        g: the notes of one narrator, then one note row.
        i: the index of a pick.
        p: one pick row.
        key: one (pick index, sheet_row) pair.
        _: an unused row label."""
    strict, semantic = set(), set()
    notes = {k: g for k, g in gold.groupby("narrator")}
    for i, p in picks.iterrows():
        for _, g in notes.get(p["narrator"], gold.iloc[:0]).iterrows():
            key = (i, g["sheet_row"])
            if g["start"] >= 0 and overlap((p["start"], p["end"]), (g["start"], g["end"])) >= frac * (g["end"] - g["start"]):
                strict.add(key)
                semantic.add(key)
            elif (p["narrator"], p["start"], p["end"], g["sheet_row"]) in judged:
                semantic.add(key)
    return dict(strict=strict, semantic=semantic)


def scores(picks, gold, mult, judged=frozenset()):
    """Takes:
        picks: a table of picks.
        gold: the hand-picked notes table.
        mult: the cap multiple.
        judged: semantic matches (default none).
    Returns:
        A DataFrame with one row per narrator: note and pick counts, strict and semantic recall, precision and F1.
    Purpose:
        Scores the capped picks per narrator, with F1 terms for the budget given by the cap.
    Variables:
        top: the capped picks.
        m: matches, strict and semantic.
        rows: the output rows.
        notes: one narrator's notes.
        mine: the indexes of that narrator's capped picks.
        row: the output row of one narrator.
        kind: strict or semantic.
        pairs: the matched pairs of that kind.
        found: the notes found.
        used: the picks that matched a note.
        i: a pick index.
        r: a note sheet_row in the matching loop, then the recall column in the F1 step.
        out: the output table.
        p: precision column."""
    top = capped(picks, gold, mult)
    m = matches(top, gold, judged)
    rows = []
    for narrator, notes in gold.groupby("narrator"):
        mine = top.index[top["narrator"] == narrator]
        row = dict(narrator=narrator, notes=len(notes), picks=len(mine))
        for kind, pairs in m.items():
            found = {r for i, r in pairs if i in mine}
            used = {i for i, _ in pairs if i in mine}
            row[f"{kind}_recall"] = len(found & set(notes["sheet_row"])) / len(notes)
            row[f"{kind}_precision"] = len(used) / len(mine) if len(mine) else 0.0
        rows.append(row)
    out = pd.DataFrame(rows)
    for kind in m:
        p, r = out[f"{kind}_precision"], out[f"{kind}_recall"]
        out[f"{kind}_f1"] = np.where(p + r > 0, 2 * p * r / (p + r).replace(0, 1), 0.0)
    return out


def cluster_agreement(true, pred, labels):
    """Takes:
        true: the team's cluster of each matched note.
        pred: the predicted cluster of each matched note.
        labels: the list of cluster names.
    Returns:
        A dict with accuracy, kappa, macro_f1, per_cluster_f1 and confusion (a DataFrame).
    Purpose:
        Measures how well the predicted clusters agree with the team's: accuracy, Cohen's kappa, macro-F1, per-cluster F1 and the confusion matrix."""
    return dict(accuracy=accuracy_score(true, pred), kappa=cohen_kappa_score(true, pred, labels=labels),
                macro_f1=f1_score(true, pred, labels=labels, average="macro", zero_division=0),
                per_cluster_f1=dict(zip(labels, f1_score(true, pred, labels=labels, average=None, zero_division=0))),
                confusion=pd.DataFrame(confusion_matrix(true, pred, labels=labels), index=labels, columns=labels))


def jsd(p, q):
    """Takes:
        p: counts of the first distribution.
        q: counts of the second distribution.
    Returns:
        The Jensen-Shannon divergence as a float between 0 and 1 (base 2).
    Purpose:
        Measures how different two count vectors are once turned into shares.
    Variables:
        m: the average of the two share vectors.
        nz: in the helper kl, a mask of the entries above zero."""
    p, q = np.asarray(p, float) / np.sum(p), np.asarray(q, float) / np.sum(q)
    m = (p + q) / 2

    def kl(a):
        """Takes:
            a: a share vector.
        Returns:
            The Kullback-Leibler divergence of a from the average m (base 2) as a float.
        Purpose:
            Helper for jsd; only entries above zero count.
        Variables:
            nz: a mask of the entries above zero."""
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / m[nz])))
    return (kl(p) + kl(q)) / 2


def deciles(starts, lengths):
    """Takes:
        starts: start offsets of the picks.
        lengths: transcript length of each pick's narrator.
    Returns:
        An array of ten shares that add up to 1 (or 0 with no picks).
    Purpose:
        Shows where in the transcript picks fall, by tenths of its length.
    Variables:
        pos: the tenth (0 to 9) of each pick."""
    pos = np.minimum((np.asarray(starts) / np.asarray(lengths) * 10).astype(int), 9)
    return np.bincount(pos, minlength=10) / max(len(pos), 1)


def stability(runs):
    """Takes:
        runs: a list of runs, each a list of (start, end) spans for one narrator.
    Returns:
        The mean pairwise Jaccard overlap as a float, or NaN with fewer than two runs.
    Purpose:
        Measures how much one narrator's picks repeat across runs; spans match by same_span.
    Variables:
        vals: the Jaccard value of each pair of runs.
        a: spans of the first run.
        b: spans of the second run.
        hit_a: spans of a that match one in b.
        hit_b: spans of b that match one in a.
        both: the average number of matching spans.
        x: a span of a.
        y: a span of b."""
    vals = []
    for a, b in itertools.combinations(runs, 2):
        hit_a = sum(any(same_span(x, y) for y in b) for x in a)
        hit_b = sum(any(same_span(y, x) for x in a) for y in b)
        both = (hit_a + hit_b) / 2
        vals.append(both / (len(a) + len(b) - both) if len(a) + len(b) - both else 1.0)
    return float(np.mean(vals)) if vals else float("nan")


def bootstrap_ci(values, n=10_000, seed=618, level=0.95):
    """Takes:
        values: one number per narrator.
        n: how many resamples (default 10,000).
        seed: the random seed (default 618).
        level: the interval level (default 0.95).
    Returns:
        A tuple (mean, lower, upper) of floats.
    Purpose:
        Gives the mean and a percentile interval from resampling narrators with replacement.
    Variables:
        v: the values as a float array.
        means: the mean of each resample."""
    v = np.asarray(values, float)
    means = np.random.default_rng(seed).choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), *map(float, np.quantile(means, [(1 - level) / 2, (1 + level) / 2]))


def sign_flip(a, b, n=10_000, seed=618):
    """Takes:
        a: per-narrator scores of the first run.
        b: per-narrator scores of the second run.
        n: how many random sign flips (default 10,000).
        seed: the random seed (default 618).
    Returns:
        The two-sided p-value as a float.
    Purpose:
        Tests the mean per-narrator difference a - b with a paired sign-flip permutation test.
    Variables:
        d: the per-narrator differences.
        signs: random plus or minus one for each flip and narrator.
        null: the mean differences under random signs, as absolute values."""
    d = np.asarray(a, float) - np.asarray(b, float)
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((1 + np.sum(null >= abs(d.mean()) - 1e-12)) / (n + 1))


def holm(pvals):
    """Takes:
        pvals: a dict {name: p-value}.
    Returns:
        A dict {name: Holm-adjusted p-value}.
    Purpose:
        Corrects several p-values with the Holm step-down method.
    Variables:
        order: names from the smallest p-value up.
        adjusted: the adjusted values.
        running: the largest adjusted value so far, which keeps them in order.
        k: the rank of a name in order.
        name: one name."""
    order = sorted(pvals, key=pvals.get)
    adjusted, running = {}, 0.0
    for k, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - k) * pvals[name]))
        adjusted[name] = running
    return adjusted

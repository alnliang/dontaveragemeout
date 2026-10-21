"""Scores for the data-expansion pipelines against the hand-picked notes (docs/data_expansion.md, section 5)."""
import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from averagemeout.collection import overlap, same_span


def capped(picks, gold, mult):
    """Each narrator's highest-scored picks, at most mult x that narrator's note count."""
    n = gold.groupby("narrator").size()
    rank = picks.groupby("narrator")["score"].rank(method="first", ascending=False)
    return picks[rank <= picks["narrator"].map(n).fillna(0) * mult]


def matches(picks, gold, judged=frozenset(), frac=0.5):
    """(pick index, note sheet_row) pairs that match: the pick covers >= frac of the note's linked span (strict), or
    a judge said they state the same fact (`judged` holds (narrator, start, end, sheet_row) keys).
    Returns {"strict": set, "semantic": set}; semantic includes strict.
    """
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
    """Per-narrator recall and precision of the capped picks, strict and semantic, plus budget F1 terms."""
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
    """Accuracy, Cohen's kappa, macro-F1, per-cluster F1 and the confusion matrix of predicted vs. team clusters."""
    return dict(accuracy=accuracy_score(true, pred), kappa=cohen_kappa_score(true, pred, labels=labels),
                macro_f1=f1_score(true, pred, labels=labels, average="macro", zero_division=0),
                per_cluster_f1=dict(zip(labels, f1_score(true, pred, labels=labels, average=None, zero_division=0))),
                confusion=pd.DataFrame(confusion_matrix(true, pred, labels=labels), index=labels, columns=labels))


def jsd(p, q):
    """Jensen-Shannon divergence (base 2, in [0, 1]) between two count vectors."""
    p, q = np.asarray(p, float) / np.sum(p), np.asarray(q, float) / np.sum(q)
    m = (p + q) / 2

    def kl(a):
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / m[nz])))
    return (kl(p) + kl(q)) / 2


def deciles(starts, lengths):
    """Share of picks in each tenth of their transcript, by start offset."""
    pos = np.minimum((np.asarray(starts) / np.asarray(lengths) * 10).astype(int), 9)
    return np.bincount(pos, minlength=10) / max(len(pos), 1)


def stability(runs):
    """Mean pairwise Jaccard of one narrator's pick spans across runs (a list of span lists); spans match by same_span."""
    vals = []
    for a, b in itertools.combinations(runs, 2):
        hit_a = sum(any(same_span(x, y) for y in b) for x in a)
        hit_b = sum(any(same_span(y, x) for x in a) for y in b)
        both = (hit_a + hit_b) / 2
        vals.append(both / (len(a) + len(b) - both) if len(a) + len(b) - both else 1.0)
    return float(np.mean(vals)) if vals else float("nan")


def bootstrap_ci(values, n=10_000, seed=618, level=0.95):
    """Mean and percentile interval from resampling narrators with replacement."""
    v = np.asarray(values, float)
    means = np.random.default_rng(seed).choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), *map(float, np.quantile(means, [(1 - level) / 2, (1 + level) / 2]))


def sign_flip(a, b, n=10_000, seed=618):
    """Two-sided paired sign-flip permutation p-value for the mean per-narrator difference a - b."""
    d = np.asarray(a, float) - np.asarray(b, float)
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((1 + np.sum(null >= abs(d.mean()) - 1e-12)) / (n + 1))


def holm(pvals):
    """Holm step-down adjusted p-values for a {name: p} dict."""
    order = sorted(pvals, key=pvals.get)
    adjusted, running = {}, 0.0
    for k, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - k) * pvals[name]))
        adjusted[name] = running
    return adjusted

"""Fits and applies the linear probes that read gender-identity information out of model activations.

A probe is a small logistic-regression classifier trained on activation vectors (the numbers a model layer produces
for a text); its logit is the raw score before it is turned into a probability. This is shared code for probe-site
calibration and for Experiments 1 and 2. It standardizes vectors, fits probes, picks the layer (one of the stacked processing steps inside the model) and the regularization
strength (how strongly the probe is kept simple) on validation data, fixes the man-woman score to a set scale (man at -0.5, woman at +0.5), and saves or loads a probe as an .npz file.
Inputs are activation arrays and labels; outputs are probe dicts and scores.

Names:
    X: a 2D array of activation vectors, one row per text.
    y: the class labels of those rows.
    C: inverse regularization strength of the logistic regression (smaller means a simpler probe).
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler


def fit(X, y, C):
    """Takes:
        X: training activation vectors, one row per text.
        y: class label of each row.
        C: inverse regularization strength.
    Returns:
        A probe dict with the feature mean and scale, the coefficients, the intercepts and the class names.
    Purpose:
        Standardizes the features, then fits an L2 logistic regression (multiclass when y has more than two classes).
    Variables:
        scaler: the fitted feature standardizer.
        clf: the fitted logistic regression.
    """
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=5000).fit(scaler.transform(X), y)
    return dict(mean=scaler.mean_, scale=scaler.scale_, coef=clf.coef_, intercept=clf.intercept_,
                classes=clf.classes_.astype(str))


def decision(p, X):
    """Takes:
        p: a probe dict from fit().
        X: activation vectors to score.
    Returns:
        A 2D array of logits: one column for a two-class probe (a positive score means the second class in classes), one column per class otherwise.
    Purpose:
        Applies the probe to new vectors and gives the raw scores.
    """
    return ((X - p["mean"]) / p["scale"]) @ p["coef"].T + p["intercept"]


def predict_proba(p, X):
    """Takes:
        p: a probe dict from fit().
        X: activation vectors to score.
    Returns:
        A 2D array of class probabilities, one row per vector and one column per class.
    Purpose:
        Turns probe logits into probabilities with a sigmoid (binary) or a softmax (more classes).
    Variables:
        z: the logits.
        q: the probability of the positive class for a binary probe.
        e: the shifted exponentials of the logits.
    """
    z = decision(p, X)
    if z.shape[1] == 1:
        q = 1 / (1 + np.exp(-z[:, 0]))
        return np.stack([1 - q, q], 1)
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def predict(p, X):
    """Takes:
        p: a probe dict from fit().
        X: activation vectors to classify.
    Returns:
        An array with the most likely class name for each row.
    Purpose:
        Gives the single most likely class for each vector.
    """
    return p["classes"][predict_proba(p, X).argmax(1)]


def best_C(X_tr, y_tr, X_val, y_val, Cs):
    """Takes:
        X_tr: training vectors.
        y_tr: training labels.
        X_val: validation vectors.
        y_val: validation labels.
        Cs: the candidate regularization strengths.
    Returns:
        A dict with the best C, its validation log-loss (how badly the probe's probabilities fit the true labels; lower is better) and its fitted probe.
    Purpose:
        Fits one probe per C and keeps the one with the lowest validation log-loss.
    Variables:
        fits: one fitted probe per C.
        losses: the validation log-loss of each probe.
        i: index of the best probe.
        C: one candidate regularization strength.
        p: one fitted probe.
    """
    fits = [fit(X_tr, y_tr, C) for C in Cs]
    losses = [log_loss(y_val, predict_proba(p, X_val), labels=p["classes"]) for p in fits]
    i = int(np.argmin(losses))
    return dict(C=Cs[i], loss=float(losses[i]), probe=fits[i])


def rank(results):
    """Takes:
        results: a list of per-layer result dicts with loss4 and loss_bin.
    Returns:
        The same results, best layer first.
    Purpose:
        Orders layers by the 4-class validation log-loss (loss4). Layers whose loss4 is equal when rounded to 4 decimals are ordered by the two-class log-loss (loss_bin).
    Variables:
        r: one per-layer result dict.
    """
    return sorted(results, key=lambda r: (round(r["loss4"], 4), r["loss_bin"]))


def select_site(get_layer, layers, y, train, val, binary, Cs):
    """Takes:
        get_layer: function that gives the activation array for one layer.
        layers: the layer numbers to try.
        y: labels for all rows.
        train: boolean mask of training rows.
        val: boolean mask of validation rows.
        binary: boolean mask of rows that are man or woman.
        Cs: the candidate regularization strengths.
    Returns:
        A list of per-layer dicts (layer, chosen C, validation loss and probe for the 4-class and the binary probe),
        ranked best first.
    Purpose:
        For each layer, picks each probe's C on validation data, then ranks the layers with rank().
    Variables:
        results: the per-layer dicts collected so far.
        layer: the layer being tried.
        X: activation vectors of that layer.
        four: best 4-class fit result.
        bt: mask of training rows that are binary.
        bv: mask of validation rows that are binary.
        two: best binary fit result.
    """
    results = []
    for layer in layers:
        X = get_layer(layer)
        four = best_C(X[train], y[train], X[val], y[val], Cs)
        bt, bv = train & binary, val & binary
        two = best_C(X[bt], y[bt], X[bv], y[bv], Cs)
        results.append(dict(layer=layer, C4=four["C"], loss4=four["loss"], probe4=four["probe"],
                            C_bin=two["C"], loss_bin=two["loss"], probe_bin=two["probe"]))
    return rank(results)


def anchor(p, X_man, X_woman):
    """Takes:
        p: a binary probe dict.
        X_man: vectors of man examples.
        X_woman: vectors of woman examples.
    Returns:
        A copy of the probe with s_center and s_scale added.
    Purpose:
        Stores the shift and stretch (s_center, s_scale) that move the mean logit of man examples to -0.5 and of woman examples to +0.5.
    Variables:
        m0: mean logit of the man examples.
        m1: mean logit of the woman examples.
    """
    m0, m1 = decision(p, X_man)[:, 0].mean(), decision(p, X_woman)[:, 0].mean()
    return dict(p, s_center=(m0 + m1) / 2, s_scale=m1 - m0)


def binary_score(p, X):
    """Takes:
        p: an anchored binary probe dict.
        X: activation vectors to score.
    Returns:
        A 1D array of anchored scores (negative is the man side, positive is the woman side).
    Purpose:
        Gives the man-woman score on the fixed -0.5 to +0.5 scale.
    """
    return (decision(p, X)[:, 0] - p["s_center"]) / p["s_scale"]


def save(path, p):
    """Takes:
        path: where to write the .npz file.
        p: a probe dict.
    Returns:
        Nothing.
    Purpose:
        Saves a probe to disk as arrays.
    Variables:
        k: a probe key.
        v: the value stored under that key.
    """
    np.savez(path, **{k: np.asarray(v) for k, v in p.items()})


def load(path):
    """Takes:
        path: the .npz file to read.
    Returns:
        A probe dict of arrays.
    Purpose:
        Loads a probe saved by save(), without allowing pickled objects.
    Variables:
        z: the opened archive.
        k: a key in the archive.
    """
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

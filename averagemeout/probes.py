import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler


def fit(X, y, C):
    """Standardize, then fit L2 logistic regression (multinomial when y has more than two classes)."""
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=5000).fit(scaler.transform(X), y)
    return dict(mean=scaler.mean_, scale=scaler.scale_, coef=clf.coef_, intercept=clf.intercept_,
                classes=clf.classes_.astype(str))


def decision(p, X):
    """Probe logits: one column for a binary probe (positive = classes[1]), one per class otherwise."""
    return ((X - p["mean"]) / p["scale"]) @ p["coef"].T + p["intercept"]


def predict_proba(p, X):
    z = decision(p, X)
    if z.shape[1] == 1:
        q = 1 / (1 + np.exp(-z[:, 0]))
        return np.stack([1 - q, q], 1)
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def predict(p, X):
    return p["classes"][predict_proba(p, X).argmax(1)]


def best_C(X_tr, y_tr, X_val, y_val, Cs):
    """Fit one probe per C and keep the one with the lowest validation log-loss."""
    fits = [fit(X_tr, y_tr, C) for C in Cs]
    losses = [log_loss(y_val, predict_proba(p, X_val), labels=p["classes"]) for p in fits]
    i = int(np.argmin(losses))
    return dict(C=Cs[i], loss=float(losses[i]), probe=fits[i])


def rank(results):
    """Order layers by 4-class val log-loss, breaking ties (to 4 decimals) by binary val log-loss."""
    return sorted(results, key=lambda r: (round(r["loss4"], 4), r["loss_bin"]))


def select_site(get_layer, layers, y, train, val, binary, Cs):
    """Per layer, choose each probe's C on val; return layers ranked by rank() with both probes attached."""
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
    """Store the affine map that puts the binary logit's man/woman means at -0.5/+0.5."""
    m0, m1 = decision(p, X_man)[:, 0].mean(), decision(p, X_woman)[:, 0].mean()
    return dict(p, s_center=(m0 + m1) / 2, s_scale=m1 - m0)


def binary_score(p, X):
    """Anchored man-woman score s (negative = man side, positive = woman side)."""
    return (decision(p, X)[:, 0] - p["s_center"]) / p["s_scale"]


def save(path, p):
    np.savez(path, **{k: np.asarray(v) for k, v in p.items()})


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

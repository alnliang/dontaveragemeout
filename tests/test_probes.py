import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from averagemeout import probes

CLASSES = np.array(["man", "woman", "nonbinary", "insufficient"])


def planted(n=240, d=16, layers=4, informative=2, seed=0):
    rng = np.random.default_rng(seed)
    k = np.arange(n) % 4
    X = rng.normal(size=(n, layers, d))
    X[:, informative, :4] += 2.0 * np.eye(4)[k]
    return X, CLASSES[k]


def test_select_site_finds_planted_layer():
    X, y = planted()
    train = np.arange(len(y)) < len(y) // 2
    ranked = probes.select_site(lambda layer: X[:, layer], range(X.shape[1]), y, train, ~train,
                                np.isin(y, ["man", "woman"]), [0.1, 1.0])
    assert ranked[0]["layer"] == 2


def test_rank_breaks_ties_by_binary_loss():
    rows = [dict(layer=0, loss4=0.10001, loss_bin=0.5), dict(layer=1, loss4=0.10002, loss_bin=0.2),
            dict(layer=2, loss4=0.3, loss_bin=0.0)]
    assert [r["layer"] for r in probes.rank(rows)] == [1, 0, 2]


def test_predict_proba_matches_sklearn():
    X, y = planted()
    x = X[:, 2]
    for mask in (np.ones(len(y), bool), np.isin(y, ["man", "woman"])):
        scaler = StandardScaler().fit(x[mask])
        clf = LogisticRegression(C=1.0, max_iter=5000).fit(scaler.transform(x[mask]), y[mask])
        np.testing.assert_allclose(probes.predict_proba(probes.fit(x[mask], y[mask], 1.0), x),
                                   clf.predict_proba(scaler.transform(x)), rtol=1e-6, atol=1e-9)


def test_anchor_puts_means_at_half():
    X, y = planted()
    x, mw = X[:, 2], np.isin(y, ["man", "woman"])
    p = probes.anchor(probes.fit(x[mw], y[mw], 1.0), x[y == "man"], x[y == "woman"])
    s = probes.binary_score(p, x)
    assert np.isclose(s[y == "man"].mean(), -0.5) and np.isclose(s[y == "woman"].mean(), 0.5)


def test_npz_round_trip(tmp_path):
    X, y = planted()
    x, y = X[:, 2], y.astype(object)
    p = probes.anchor(probes.fit(x, y, 1.0), x[y == "man"], x[y == "woman"])
    probes.save(tmp_path / "p.npz", p)
    q = probes.load(tmp_path / "p.npz")
    assert np.array_equal(probes.predict(p, x), probes.predict(q, x))
    np.testing.assert_allclose(probes.predict_proba(p, x), probes.predict_proba(q, x))

"""End-to-end smoke of scripts/analyze_cancel_vs_dimension.py on tiny synthetic caches and a fake frozen bundle."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from test_experiment_runner import load_script

mod = load_script(Path(__file__).parents[1] / "scripts" / "analyze_cancel_vs_dimension.py", "cvd")
D = 12


def probe(i, classes=("excluded", "affirmed")):
    coef = np.zeros((1, D)); coef[0, i] = 1.0
    return {"coef": coef, "intercept": np.zeros(1), "mean": np.zeros(D), "scale": np.ones(D), "classes": np.array(classes)}


def fake_bundle(_):
    m = {"coef": np.eye(2, D), "intercept": np.zeros(2), "mean": np.zeros(D), "scale": np.ones(D), "classes": np.array(["x", "y"])}
    return {"metadata": {"source_sha256": {"binary_probe": "h"}}, "axes": {"manhood": probe(0), "womanhood": probe(1)}, "binary_probe": probe(2),
            "models": {"semantic_2d": m, "full": m}, "projection": {"center": np.zeros(D), "direction": np.eye(D)[2],
                                                                    "pca_components": np.eye(2, D)}}


def cache(root, texts, vecs):
    root.mkdir(parents=True)
    pd.DataFrame({"text_id": texts}).to_csv(root / "index.csv", index=False)
    np.save(root / "states.npy", np.array(vecs, dtype=np.float32))


def fake_load(root):
    return pd.read_csv(root / "index.csv", dtype=str), np.load(root / "states.npy"), {"probe_sha256": {"binary": "h"}}


class Smoke(unittest.TestCase):
    def test_runs_and_detects_cancel(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cases = pd.DataFrame({"group_id": ["g1"], "speaker_name": ["s"], "a_detail_id": ["da"], "b_detail_id": ["db"]})
            (td / "data/derived/combinations/dev").mkdir(parents=True)
            cases.to_csv(td / "data/derived/combinations/dev/cases.csv", index=False)
            (td / "outputs/combinations/dev").mkdir(parents=True)
            pd.DataFrame({"group_id": "g1", "condition": ["I", "A", "B"], "text_id": ["I", "IA", "IB"]}).to_csv(
                td / "outputs/combinations/dev/conditions.csv", index=False)
            (td / "outputs/experiments/detailonly_dev").mkdir(parents=True)
            rows = [("da", c, f"{c}_da") for c in ("A0", "N1A", "N2A", "N3A")] + [
                ("db", c, f"{c}_db") for c in ("A0", "N1A", "N2A", "N3A")] + [("", f"N{k}", f"N{k}") for k in (1, 2, 3)]
            pd.DataFrame(rows, columns=["detail_id", "condition", "text_id"]).to_csv(
                td / "outputs/experiments/detailonly_dev/conditions.csv", index=False)
            e = np.eye(D)
            cache(td / "outputs/activations/combinations/dev", ["I", "IA", "IB"], [3 * e[0], np.zeros(D), 3 * e[0] + e[8]])
            ids = [r[2] for r in rows]
            vec = {i: np.zeros(D) for i in ids}
            for k in (1, 2, 3):
                vec[f"N{k}A_da"] = -3 * e[0]
                vec[f"N{k}A_db"] = e[8]
            cache(td / "outputs/activations/experiments/detailonly_dev", ids, [vec[i] for i in ids])
            mod.ROOT, mod.OUTPUTS, mod.load_bundle = td, td / "outputs", fake_bundle
            mod.load_activation_cache = fake_load
            mod.check_cache_compatibility = lambda b, m: None
            mod.predicted_targets = lambda b, X, view: np.argmax(X[:, :2], axis=1)
            mod.run("dev", None, td / "out")
            c = pd.read_csv(td / "out/case_effects.csv").set_index("side")
            self.assertAlmostEqual(c.loc["a", "kappa"], 1.0)
            self.assertAlmostEqual(c.loc["b", "kappa"], 0.0)
            self.assertAlmostEqual(c.loc["b", "share_gender"], 0.0)
            self.assertTrue((td / "out/summary.csv").exists())


if __name__ == "__main__":
    unittest.main()

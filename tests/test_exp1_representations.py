"""Checks the Experiment 1 representation comparison: projections, train and validation isolation, and frozen test use.

This file belongs to Experiment 1 (representation comparison: manhood and womanhood measurements
fitted on calibration statements). It works on invented statements with random states (activations,
the numbers a model layer produces) and a made-up binary probe (a small classifier on those states).
It checks projections, fitting, saving and loading of the fitted bundle, paired effects and the
command line script. Output goes only to temporary folders. No GPU or model is needed.
"""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from averagemeout import probes
from averagemeout import exp1_representations as R
from averagemeout.data import ROOT


def fixture():
    """Takes:
        Nothing.
    Returns:
        A tuple of the calibration table, a states array of shape (rows, 5) and a binary probe dict.
    Purpose:
        Builds six invented statements per class and split, with states that peak in the column of their class.
    Variables:
        rng: seeded random generator for the state noise.
        labels: the four class names.
        rows: calibration rows being built.
        states: state vectors being built.
        part: split name (train, val or test).
        cls: position of the class in the label list.
        label: class name.
        repeat: counter that makes each text and family unique.
        state: the state vector for one row.
        binary: parameters of the invented man-versus-woman probe.
    """
    rng = np.random.default_rng(618)
    labels = ["insufficient", "man", "nonbinary", "woman"]
    rows, states = [], []
    for part in ("train", "val", "test"):
        for cls, label in enumerate(labels):
            for repeat in range(6):
                rows.append({"text_id": f"{part}-{label}-{repeat}", "class": label, "target": label,
                             "split": part, "kind": "statement", "family": f"family-{repeat % 2}", "shape": "alone"})
                state = rng.normal(scale=.1, size=5)
                state[cls] += 2
                states.append(state)
    binary = {"mean": np.zeros(5), "scale": np.array([4., 1., 3., 1., 2.]),
              "coef": np.array([[2., 1., 0., 0., 0.]]), "intercept": np.array([.3]),
              "classes": np.array(["man", "woman"]), "s_center": np.array(.2), "s_scale": np.array(2.)}
    return pd.DataFrame(rows), np.asarray(states), binary


def load_script():
    """Takes:
        Nothing.
    Returns:
        The loaded module object for the representation analysis script.
    Purpose:
        Loads the script by path so its main function can be called in tests.
    Variables:
        spec: import spec built from the script path.
        module: the new module made from the spec and executed.
    """
    spec = importlib.util.spec_from_file_location("exp1_analyze_representations", ROOT / "scripts" / "exp1_analyze_representations.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RepresentationTests(unittest.TestCase):
    def test_raw_standardized_direction_decomposes_and_removes_binary_variation(self):
        """Checks that the raw-space binary direction splits each state into a coordinate and a residual and that the residual carries no binary probe variation."""
        cal, X, binary = fixture()
        train = cal["split"].to_numpy() == "train"
        projection = R.fit_views(X[train], binary)
        expected = np.array([.5, 1., 0., 0., 0.])
        expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(projection["direction"], expected)
        coordinate = R.transform_view(projection, X, "binary_only")
        residual = R.transform_view(projection, X, "residual")
        np.testing.assert_allclose(residual @ projection["direction"], 0, atol=1e-14)
        np.testing.assert_allclose(residual + coordinate * projection["direction"], X - X[train].mean(0), atol=1e-14)
        logits = probes.decision(binary, residual + projection["center"])
        np.testing.assert_allclose(logits, np.repeat(logits[:1], len(X), axis=0), atol=1e-14)
        # Subtracting standardized coef instead would leave a measurable raw logit.
        wrong = binary["coef"][0] / np.linalg.norm(binary["coef"])
        wrong_residual = X - (X @ wrong[:, None]) * wrong
        self.assertGreater(np.std(probes.decision(binary, wrong_residual)), .1)

    def test_center_scalers_and_models_use_train_only_and_never_test(self):
        """Checks that the centre, scalers and models are fitted on train rows only and that changing test data cannot alter them."""
        cal, X, binary = fixture()
        bundle = R.fit_readouts(cal, X, binary, [.01, .1], labels=sorted(cal["target"].unique()))
        train = cal["split"].to_numpy() == "train"
        np.testing.assert_allclose(bundle["projection"]["center"], X[train].mean(0))
        for view in R.VIEWS:
            np.testing.assert_allclose(bundle["models"][view]["mean"], R.transform_view(bundle["projection"], X[train], view).mean(0), atol=1e-12)
            self.assertEqual(set(bundle["models"][view]["classes"]), set(cal["target"]))
        # Changing test data/labels has no influence on fit, center, C, or coefficients.
        changed_cal, changed_X = cal.copy(), X.copy()
        test = cal["split"].to_numpy() == "test"
        changed_X[test] += 1e6
        changed_cal.loc[test, "target"] = "unseen-test-label"
        changed = R.fit_readouts(changed_cal, changed_X, binary, [.01, .1], labels=sorted(cal["target"].unique()))
        np.testing.assert_array_equal(changed["projection"]["center"], bundle["projection"]["center"])
        self.assertEqual(changed["metadata"]["selection"], bundle["metadata"]["selection"])
        for view in R.VIEWS:
            np.testing.assert_array_equal(changed["models"][view]["coef"], bundle["models"][view]["coef"])
        with self.assertRaisesRegex(ValueError, "absent from training"):
            R.evaluate(changed, changed_cal, changed_X, "test")

    def test_exact_custom_targets_require_coverage_and_no_inferred_labels(self):
        """Checks that custom targets are attached exactly, that duplicate or unknown ids raise ValueError, and that missing validation coverage fails."""
        cal, X, binary = fixture()
        targets = cal.loc[cal["class"].isin(["man", "woman"]), ["text_id", "target"]].copy()
        targets["target"] = targets["target"].map({"man": "communicated-a", "woman": "communicated-b"})
        annotated, labels = R.attach_targets(cal, targets)
        self.assertEqual(labels, ["communicated-a", "communicated-b"])
        self.assertTrue((annotated.loc[cal["class"] == "nonbinary", "target"] == "").all())
        bundle = R.fit_readouts(annotated, X, binary, [.1], labels)
        self.assertTrue(all(set(p["classes"]) == set(labels) for p in bundle["models"].values()))
        for bad in (pd.concat([targets, targets.head(1)]), pd.DataFrame({"text_id": ["not-a-calibration-id"], "target": ["x"]})):
            with self.assertRaises(ValueError):
                R.attach_targets(cal, bad)
        annotated.loc[(annotated["split"] == "val") & (annotated["target"] == "communicated-b"), "target"] = ""
        with self.assertRaisesRegex(ValueError, "Every target class"):
            R.fit_readouts(annotated, X, binary, [.1], labels)

    def test_linear_score_contrasts_and_frozen_bundle_integrity(self):
        """Checks that scores have zero interaction for additive states, that a saved bundle reloads with the same scores, and that a modified file is detected."""
        cal, X, binary = fixture()
        bundle = R.fit_readouts(cal, X, binary, [.1])
        base, a, b = X[0], X[1] - X[0], X[2] - X[0]
        combined = np.stack([base, base+a, base+b, base+a+b])
        scores = R.score_vectors(bundle, combined)
        np.testing.assert_allclose(scores.iloc[3] - scores.iloc[1] - scores.iloc[2] + scores.iloc[0], 0, atol=1e-12)
        self.assertIn("repr_residual_logit_nonbinary", scores)
        self.assertFalse(any("prediction" in c for c in scores))
        with tempfile.TemporaryDirectory() as directory:
            R.save_bundle(directory, bundle)
            restored = R.load_bundle(directory)
            np.testing.assert_allclose(R.score_vectors(restored, X), R.score_vectors(bundle, X))
            with open(Path(directory) / "residual.npz", "ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "modified"):
                R.load_bundle(directory)

    def test_cache_provenance_rejects_other_site(self):
        """Checks that cache compatibility raises ValueError when the layer or the site hash differs from the frozen one."""
        metadata = {"model": {"name": "test-model"}, "layer": 3, "position": "prompt_end", "prompt": "bare",
                    "source_sha256": {"site": "abc"}}
        manifest = {k: metadata[k] for k in ("model", "layer", "position", "prompt")} | {"site_sha256": "abc"}
        R.check_cache_compatibility({"metadata": metadata}, manifest)
        with self.assertRaisesRegex(ValueError, "layer"):
            R.check_cache_compatibility({"metadata": metadata}, manifest | {"layer": 4})
        with self.assertRaisesRegex(ValueError, "different frozen"):
            R.check_cache_compatibility({"metadata": metadata}, manifest | {"site_sha256": "other"})

    def test_cli_scores_experimental_cache_to_requested_small_csv(self):
        """Checks that the script scores a cache of experimental texts into the requested CSV and writes the provenance and effect files beside it."""
        from averagemeout.activation_cache import save_activation_cache
        from averagemeout.data import text_id
        module = load_script()
        cal, X, binary = fixture()
        bundle = R.fit_readouts(cal, X, binary, [.1])
        cfg = {"model": {"name": "synthetic-fixture"}}
        site = {"layer": 1, "position": "prompt_end", "calibration_sha256": "fixture-calibration"}
        bundle["metadata"].update(model=cfg["model"], layer=1, position="prompt_end", prompt="bare",
                                  source_sha256={"site": "fixture-site"})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            modeldir, cache, destination = root / "models", root / "cache", root / "reports" / "scores.csv"
            R.save_bundle(modeldir, bundle)
            texts = ["Exact quote preserved.", "Exact quote preserved.\n\nA separate paraphrase."]
            index = pd.DataFrame({"text_id": [text_id(text) for text in texts], "text": texts})
            save_activation_cache(cache, index, X[:2], cfg, site, extra={"site_sha256": "fixture-site"})
            conditions = index.assign(group_id="pair_1", speaker_name="speaker", split="dev", condition=["I", "IA"])
            condition_file = root / "conditions.csv"
            conditions.to_csv(condition_file, index=False)
            with patch("builtins.print"):
                module.main(["--out", str(modeldir), "--activation-cache", str(cache), "--scores-out", str(destination), "--conditions", str(condition_file)])
            result = pd.read_csv(destination, keep_default_na=False)
            self.assertEqual(result["text"].tolist(), texts)
            self.assertIn("repr_full_logit_nonbinary", result)
            self.assertTrue(destination.with_suffix(".provenance.json").exists())
            self.assertTrue(destination.with_name("scores_pair_effects.csv").exists())
            self.assertTrue(destination.with_name("scores_speaker_effects.csv").exists())
            self.assertTrue(destination.with_name("scores_summary.csv").exists())

    def test_paired_effects_weight_speakers_equally_and_validate_mapping(self):
        """Checks that paired effects average over speakers rather than pairs and raise ValueError for mismatched speaker, split, text type, missing scores or changed baseline."""
        from averagemeout.data import text_id
        baseline = "I am agender."
        records = []
        scores = [{"text_id": text_id(baseline), "text": baseline, "s": 0.0}]
        for number, (speaker, effect) in enumerate([("prolific", 1.), ("prolific", 1.), ("prolific", 1.), ("other", 5.)]):
            full = baseline + f"\n\nPersonal detail {number}."
            scores.append({"text_id": text_id(full), "text": full, "s": effect})
            for condition, text in (("I", baseline), ("IA", full)):
                records.append({"group_id": f"pair_{number}", "speaker_name": speaker, "split": "dev",
                                "condition": condition, "text_id": text_id(text), "text": text,
                                "identity_text_type": "quoted"})
        conditions, measurements = pd.DataFrame(records), pd.DataFrame(scores)
        pairs, by_speaker, summary = R.paired_effects(conditions, measurements)
        self.assertEqual(len(pairs), 4)
        self.assertEqual(len(by_speaker), 2)
        self.assertEqual(summary["mean_delta"].iat[0], 3.)
        self.assertEqual(summary["mean_abs_delta"].iat[0], 3.)
        self.assertEqual(summary["n_pairs"].iat[0], 4)
        self.assertNotEqual(summary["mean_delta"].iat[0], pairs["delta"].mean())
        for column, value in (("speaker_name", "mismatched speaker"), ("split", "heldout"), ("identity_text_type", "paraphrased")):
            altered = conditions.copy()
            altered.loc[1, column] = value
            with self.assertRaises(ValueError):
                R.paired_effects(altered, measurements)
        with self.assertRaisesRegex(ValueError, "Missing cached"):
            R.paired_effects(conditions, measurements.iloc[:-1])
        altered, changed_scores = conditions.copy(), measurements.copy()
        altered.loc[1, "text"] = "Different identity.\n\nPersonal detail 0."
        altered.loc[1, "text_id"] = text_id(altered.loc[1, "text"])
        changed_scores.loc[1, ["text", "text_id"]] = altered.loc[1, ["text", "text_id"]]
        with self.assertRaisesRegex(ValueError, "identity baseline"):
            R.paired_effects(altered, changed_scores)

    def test_cli_test_is_explicit_frozen_and_not_repeated(self):
        """Checks that test scoring needs validation first, uses the frozen models without refitting, and cannot be repeated or overwrite results."""
        module = load_script()
        cal, X, binary = fixture()
        labels = sorted(cal["target"].unique())
        site = {"layer": 1, "position": "prompt_end", "validated": True}
        cfg = {"model": {"name": "synthetic-fixture"}, "probes": {"C": [.1]}}
        with tempfile.TemporaryDirectory() as directory:
            args = ["--out", directory]
            with patch.object(module, "load_config", return_value=cfg), \
                 patch.object(module, "_calibration_inputs", return_value=(cal, X, binary, labels, site, {"site": "fixture"})), \
                 patch.object(module, "write_env"), patch("builtins.print"):
                with self.assertRaises(FileNotFoundError):
                    module.main(args + ["--score-test"])
                module.main(args)
                self.assertTrue((Path(directory) / "val_report.json").exists())
                self.assertFalse((Path(directory) / "test_report.json").exists())
                frozen = {p.name: p.read_bytes() for p in Path(directory).glob("*.npz")}
                with patch.object(R, "fit_readouts", side_effect=AssertionError("test must never refit")):
                    module.main(args + ["--score-test"])
                self.assertTrue((Path(directory) / "test_report.json").exists())
                for filename, contents in frozen.items():
                    self.assertEqual((Path(directory) / filename).read_bytes(), contents)
                with self.assertRaises(FileExistsError):
                    module.main(args + ["--score-test"])
                with self.assertRaises(FileExistsError):
                    module.main(args)


if __name__ == "__main__":
    unittest.main()

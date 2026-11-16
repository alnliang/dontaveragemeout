"""Checks the Experiment 1 two-axis comparison (manhood axis and womanhood axis) on invented data.

This file belongs to Experiment 1 (representation comparison: manhood and womanhood measurements
fitted on calibration statements). Each axis is a probe (a small classifier on activations, the
numbers a model layer produces) that separates affirmed from excluded. The tests check fitting,
test-set isolation, scoring, evaluation and saving of the fitted bundle. Input is a made-up table of
statements and random states; output goes only to temporary folders.
"""
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from averagemeout import exp1_identity_axes as A
from averagemeout import probes


def fixture():
    """Takes:
        Nothing.
    Returns:
        A tuple of the calibration table, a states array of shape (rows, 9) and a binary probe dict.
    Purpose:
        Builds five invented statements per target and split, with states that carry the manhood and
        womanhood relations in the first two columns and the target in the next ones.
    Variables:
        rng: seeded random generator for the state noise.
        known: maps each target to its (manhood, womanhood) relations.
        rows: calibration rows being built.
        states: state vectors being built.
        part: split name (train, val or test).
        j: position of the target in the target list.
        repeat: counter that makes each text and family unique.
        mr: manhood relation of the current target.
        wr: womanhood relation of the current target.
        state: the state vector for one row.
        binary: parameters of the invented man-versus-woman probe.
    """
    rng = np.random.default_rng(618)
    known = {"man_only": ("affirmed", "excluded"), "woman_only": ("excluded", "affirmed"),
             "both": ("affirmed", "affirmed"), "genderless": ("excluded", "excluded"),
             "other_gender": ("excluded", "excluded"),
             "nonbinary_unspecified": ("unspecified", "unclear"),
             "unspecified": ("unspecified", "unspecified")}
    rows, states = [], []
    for part in ("train", "val", "test"):
        for j, target in enumerate(A.TARGETS):
            for repeat in range(5):
                mr, wr = known[target]
                rows.append({"text_id": f"{part}-{target}-{repeat}", "text": f"Example {part} {target} {repeat}",
                             "split": part, "family": f"family-{repeat % 2}", "target": target,
                             "manhood_relation": mr, "womanhood_relation": wr})
                state = rng.normal(scale=.05, size=9)
                state[:2] += [{"affirmed": 2, "excluded": -2}.get(relation, 0) for relation in (mr, wr)]
                state[j + 2] += 1
                states.append(state)
    binary = {"mean": np.zeros(9), "scale": np.array([2., 3., *([1.] * 7)]),
              "coef": np.array([[-2., 3., *([0.] * 7)]]), "intercept": np.array([.3]),
              "classes": np.array(["man", "woman"]), "s_center": np.array(.2), "s_scale": np.array(2.)}
    return pd.DataFrame(rows), np.asarray(states), binary


class IdentityAxisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Takes:
            Nothing.
        Returns:
            Nothing.
        Purpose:
            Builds the fixture once and fits one shared bundle for all tests in this class.
        """
        cls.cal, cls.X, cls.binary = fixture()
        cls.bundle = A.fit_comparison(cls.cal, cls.X, cls.binary, [.1, 1.])

    def test_axes_positive_means_affirmed_and_unknown_never_trains_as_excluded(self):
        """Checks that a positive axis logit means affirmed and that unknown rows never enter an axis fit or its C choice."""
        train = self.cal["split"].to_numpy() == "train"
        for axis in A.AXES:
            p = self.bundle["axes"][axis]
            self.assertEqual(list(p["classes"]), ["excluded", "affirmed"])
            relation = self.cal[f"{axis}_relation"].to_numpy()
            known = np.isin(relation, A.KNOWN_RELATIONS)
            np.testing.assert_allclose(p["mean"], self.X[train & known].mean(0))
            logits = probes.decision(p, self.X)[:, 0]
            self.assertTrue((logits[relation == "affirmed"] > 0).all())
            self.assertTrue((logits[relation == "excluded"] < 0).all())
            counts = self.bundle["metadata"]["axis_selection"][axis]
            self.assertEqual(counts["n_train_known"], int((train & known).sum()))
            self.assertEqual(counts["n_train_unspecified_or_unclear"], 10)
        # Mutating all unknown train/val states can affect generic/target models,
        # but cannot enter either semantic-axis fit or its C selection.
        unknown = self.cal["target"].isin(["nonbinary_unspecified", "unspecified"]).to_numpy()
        changed_X = self.X.copy()
        changed_X[unknown] += 100
        changed = A.fit_comparison(self.cal, changed_X, self.binary, [.1, 1.])
        for axis in A.AXES:
            for key in ("mean", "scale", "coef", "intercept"):
                np.testing.assert_array_equal(changed["axes"][axis][key], self.bundle["axes"][axis][key])
        self.assertEqual(changed["metadata"]["axis_selection"], self.bundle["metadata"]["axis_selection"])

    def test_test_targets_relations_and_states_do_not_fit_any_model(self):
        """Checks that changing the test split cannot change any fitted model and that unknown test targets are rejected at evaluation."""
        test = self.cal["split"].to_numpy() == "test"
        changed_cal, changed_X = self.cal.copy(), self.X.copy()
        changed_X[test] += 10000
        changed_cal.loc[test, "target"] = "not-a-training-target"
        changed_cal.loc[test, "manhood_relation"] = "not-a-training-relation"
        changed = A.fit_comparison(changed_cal, changed_X, self.binary, [.1, 1.])
        for key in self.bundle["projection"]:
            np.testing.assert_array_equal(changed["projection"][key], self.bundle["projection"][key])
        for kind in ("axes", "models"):
            for view in self.bundle[kind]:
                np.testing.assert_array_equal(changed[kind][view]["coef"], self.bundle[kind][view]["coef"])
        self.assertEqual(changed["metadata"], self.bundle["metadata"])
        with self.assertRaisesRegex(ValueError, "Unknown test targets"):
            A.evaluate(changed, changed_cal, changed_X, "test")

    def test_pca_is_train_only_and_semantic_axes_are_not_forced_orthogonal(self):
        """Checks that the PCA projection uses train rows only and that the two semantic axes are not forced to be at right angles."""
        train = self.cal["split"].to_numpy() == "train"
        pca = PCA(n_components=2, svd_solver="full").fit(self.X[train])
        np.testing.assert_allclose(self.bundle["projection"]["pca_components"], pca.components_)
        np.testing.assert_allclose(self.bundle["projection"]["center"], self.X[train].mean(0))
        normals = np.stack([self.bundle["axes"][axis]["coef"][0] / self.bundle["axes"][axis]["scale"] for axis in A.AXES])
        cosine = normals[0] @ normals[1] / np.prod(np.linalg.norm(normals, axis=1))
        self.assertAlmostEqual(self.bundle["metadata"]["semantic_raw_direction_cosine"], cosine)
        self.assertEqual(self.bundle["metadata"]["semantic_raw_direction_rank"], np.linalg.matrix_rank(normals))
        self.assertGreater(abs(cosine), 1e-5)
        semantics = A.transform_view(self.bundle, self.X, "semantic_2d")
        np.testing.assert_allclose(semantics[:, 0], probes.decision(self.bundle["axes"]["manhood"], self.X)[:, 0])
        np.testing.assert_allclose(A.transform_view(self.bundle, self.X, "semantic_difference")[:, 0], semantics[:, 1] - semantics[:, 0])
        np.testing.assert_allclose(A.transform_view(self.bundle, self.X, "generic_1d"), A.transform_view(self.bundle, self.X, "generic_2d")[:, :1])

    def test_scores_are_affine_and_keep_seven_target_classes(self):
        """Checks that scores are affine in the states (zero interaction) and that every view keeps all seven target classes and gives no probabilities."""
        base, a, b = self.X[0], self.X[1] - self.X[0], self.X[2] - self.X[0]
        states = np.stack([base, base+a, base+b, base+a+b])
        scores = A.score_vectors(self.bundle, states)
        np.testing.assert_allclose(scores.iloc[3] - scores.iloc[1] - scores.iloc[2] + scores.iloc[0], 0, atol=1e-12)
        for view in A.VIEWS:
            self.assertEqual(set(self.bundle["models"][view]["classes"]), set(A.TARGETS))
            self.assertIn(f"repr_{view}_logit_other_gender", scores)
            self.assertIn(f"repr_{view}_logit_genderless", scores)
        self.assertIn("axis_difference_logit", scores)
        self.assertFalse(any("prob" in column or "prediction" in column for column in scores))

    def test_arrangement_and_axis_quality_exclude_unknown_relations(self):
        """Checks that axis and arrangement metrics count only rows with known relations and leave unknown rows unscored."""
        metrics, predictions = A.evaluate(self.bundle, self.cal, self.X, "test")
        axes = metrics[(metrics["task"] == "axis_relation") & (metrics["grouping"] == "all")]
        self.assertEqual(len(axes), 2)
        self.assertTrue((axes["n"] == 25).all())
        self.assertTrue((axes["accuracy"] == 1).all())
        self.assertTrue((axes["affirmed_auroc"] == 1).all())
        for axis in A.AXES:
            p = self.bundle["axes"][axis]
            known = (self.cal["split"] == "test") & self.cal[f"{axis}_relation"].isin(A.KNOWN_RELATIONS)
            y = self.cal.loc[known, f"{axis}_relation"].to_numpy()
            probabilities = probes.predict_proba(p, self.X[known])
            true_columns = np.array([list(p["classes"]).index(label) for label in y])
            expected_loss = -np.log(probabilities[np.arange(len(y)), true_columns]).mean()
            observed_loss = axes.loc[axes["view"] == axis, "log_loss"].iat[0]
            self.assertAlmostEqual(observed_loss, expected_loss)
            self.assertLess(observed_loss, .1)
        unknown = predictions[(predictions["task"] == "axis_relation") & predictions["target"].isin(["nonbinary_unspecified", "unspecified"])]
        self.assertFalse(unknown["evaluable"].any())
        self.assertTrue(unknown["correct"].isna().all())
        self.assertFalse(np.isclose(unknown["axis_logit"].to_numpy(), 0).all())
        report, coordinates = A.arrangement_report(self.bundle, self.cal, self.X, "test")
        all_rows = report[report["grouping"] == "all"].iloc[0]
        self.assertEqual(all_rows["n_total"], 35)
        self.assertEqual(all_rows["n_eligible"], 25)
        self.assertEqual(all_rows["joint_accuracy"], 1)
        noinfo = coordinates[coordinates["target"] == "unspecified"]
        self.assertTrue(noinfo["arrangement_correct"].isna().all())
        self.assertFalse(noinfo["arrangement_evaluable"].any())
        missing = report[(report["grouping"] == "target") & (report["group"] == "unspecified")].iloc[0]
        self.assertEqual(missing["n_eligible"], 0)
        self.assertTrue(pd.isna(missing["joint_accuracy"]))

    def test_missing_coverage_bad_relations_and_nonfinite_fail(self):
        """Checks that fitting raises ValueError for unknown labels, missing target or relation coverage, non-finite states and a bad C grid."""
        for bad in ("target", "manhood_relation"):
            cal = self.cal.copy()
            cal.loc[0, bad] = "bad"
            with self.assertRaisesRegex(ValueError, "Unknown train"):
                A.fit_comparison(cal, self.X, self.binary, [.1])
        cal = self.cal.copy()
        cal.loc[(cal["split"] == "val") & (cal["target"] == "other_gender"), "target"] = "genderless"
        with self.assertRaisesRegex(ValueError, "Every identity target"):
            A.fit_comparison(cal, self.X, self.binary, [.1])
        cal = self.cal.copy()
        cal.loc[cal["split"] == "val", "womanhood_relation"] = "unspecified"
        with self.assertRaisesRegex(ValueError, "Both affirmed and excluded womanhood"):
            A.fit_comparison(cal, self.X, self.binary, [.1])
        X = self.X.copy()
        X[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            A.fit_comparison(self.cal, X, self.binary, [.1])
        with self.assertRaisesRegex(ValueError, "C grid"):
            A.fit_comparison(self.cal, self.X, self.binary, [0])

    def test_save_load_preserves_models_verifies_hashes_and_refuses_overwrite(self):
        """Checks that a saved bundle reloads with identical scores, refuses overwrite and non-empty folders, and detects a modified file."""
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "models"
            A.save_bundle(destination, self.bundle)
            restored = A.load_bundle(destination)
            np.testing.assert_allclose(A.score_vectors(restored, self.X), A.score_vectors(self.bundle, self.X))
            with self.assertRaises(FileExistsError):
                A.save_bundle(destination, self.bundle)
            with open(destination / "axis_manhood.npz", "ab") as stream:
                stream.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "modified"):
                A.load_bundle(destination)
            other = Path(directory) / "nonempty"
            other.mkdir()
            (other / "unrelated.txt").write_text("preserve")
            with self.assertRaises(FileExistsError):
                A.save_bundle(other, self.bundle)

    def test_manifest_file_inventory_and_cache_provenance_are_validated(self):
        """Checks that loading rejects unexpected files in the manifest and that cache compatibility fails when the site hash differs."""
        with tempfile.TemporaryDirectory() as directory:
            A.save_bundle(directory, self.bundle)
            path = Path(directory) / "metadata.json"
            metadata = json.loads(path.read_text())
            metadata["frozen_file_sha256"]["../elsewhere"] = "abc"
            path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "unexpected files"):
                A.load_bundle(directory)
        metadata = {"model": {"name": "test"}, "layer": 1, "position": "prompt_end", "prompt": "bare", "source_sha256": {"site": "abc"}}
        manifest = {key: metadata[key] for key in ("model", "layer", "position", "prompt")} | {"site_sha256": "abc"}
        A.check_cache_compatibility({"metadata": metadata}, manifest)
        with self.assertRaisesRegex(ValueError, "different frozen"):
            A.check_cache_compatibility({"metadata": metadata}, manifest | {"site_sha256": "other"})


if __name__ == "__main__":
    unittest.main()

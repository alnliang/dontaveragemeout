"""Checks the Experiment 2 detail-combination builder and analysis: provenance, split isolation and interaction effects.

This file belongs to Experiment 2 (detail combination: I / A / B / AB / BA inputs and interaction and
order effects). It builds combinations from small invented pair tables, checks the exact text
assembly, review gate and exclusions, and checks interaction and order effects on made-up scores.
It also runs the build and analysis scripts into a temporary folder and reads the real raw tables
once to confirm they are not changed. No GPU or model is needed.
"""
import contextlib
import io
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from averagemeout import exp2_composition as C
from averagemeout import data as D


class CompositionTests(unittest.TestCase):
    def fixture(self):
        """Takes:
            Nothing.
        Returns:
            A tuple of pairs, notes and splits tables built from seven invented rows for three speakers.
        Purpose:
            Gives tests a case where one identity string is shared by several people, so a pairing
            across people must never be allowed.
        Variables:
            rows: pair rows being built.
            speaker: speaker name of a row.
            baseline: identity text of a row.
            detail: detail text of a row.
            cluster: detail cluster of a row.
            pairs: the pair table.
            notes: the unique detail notes taken from pairs.
            splits: maps each speaker to dev or heldout.
        """
        # Same identity string across people must never permit a cross-person pairing.
        rows = []
        for speaker, baseline, detail, cluster in [
            ("One", '"I have no gender."', '"I play drums."', "Hobbies/Affinities"),
            ("One", '"I have no gender."', "I study history", "Academics"),
            ("One", '"I have no gender."', '"I play drums."', "Hobbies/Affinities"),
            ("Two", '"I have no gender."', "I paint", "Hobbies/Affinities"),
            ("Two", '"I have no gender."', "I garden", "Hobbies/Affinities"),
            ("Three", "I am a trans woman", "I dance", "Hobbies/Affinities"),
            ("Three", "I am a trans woman", "I teach", "Career/Work"),
        ]:
            rows.append(dict(speaker_name=speaker, reduced_text=baseline, removed_detail=detail,
                             full_text=baseline + "\n\n" + detail, detail_cluster=cluster,
                             identity_text_type="Quoted" if baseline.startswith('"') else "Paraphrased",
                             detail_text_type="Quoted" if detail.startswith('"') else "Paraphrased", comparison_scope="example"))
        pairs = pd.DataFrame(rows)
        notes = pairs[["speaker_name", "removed_detail", "detail_cluster"]].rename(columns={"removed_detail": "note_text", "detail_cluster": "cluster"}).drop_duplicates()
        splits = pd.DataFrame({"speaker_name": ["One", "Two", "Three"], "split": ["dev", "dev", "heldout"]})
        return pairs, notes, splits

    def test_exact_assembly_dedup_mapping_and_split_isolation(self):
        """Checks that conditions are assembled exactly, shared baselines are deduplicated, the input is not changed and each split keeps only its own speakers."""
        pairs, notes, splits = self.fixture()
        before = pairs.copy(deep=True)
        conditions, texts, cases, excluded, review, manifest = C.build_combinations(pairs, notes, splits)
        pd.testing.assert_frame_equal(before, pairs)
        self.assertEqual(len(cases), 2)
        self.assertEqual(len(conditions), 10)
        self.assertEqual(set(cases.speaker_name), {"One", "Two"})
        # Baseline shared across speakers deduplicates inference only, retaining two maps.
        self.assertEqual(len(texts), 9)
        self.assertEqual(conditions.loc[conditions.condition == "I", "text_id"].nunique(), 1)
        for case in cases.to_dict("records"):
            part = conditions[conditions.group_id == case["group_id"]].set_index("condition")
            self.assertEqual(part.loc["AB", "text"], case["identity_text"] + "\n\n" + case["a_text"] + "\n\n" + case["b_text"])
            self.assertEqual(part.loc["BA", "text"], case["identity_text"] + "\n\n" + case["b_text"] + "\n\n" + case["a_text"])
        self.assertIn("2;4", set(review.sheet_rows))
        self.assertEqual(manifest["review_status_counts"], {"unreviewed": 2})
        self.assertTrue(excluded.empty)
        heldout = C.build_combinations(pairs, notes, splits, split="heldout")
        self.assertEqual(set(heldout[2].speaker_name), {"Three"})

    def test_whitespace_baselines_never_combined(self):
        """Checks that a baseline differing only in whitespace is not combined with the others."""
        pairs, notes, splits = self.fixture()
        pairs.loc[1, "reduced_text"] = '"I  have no gender."'
        pairs.loc[1, "full_text"] = pairs.loc[1, "reduced_text"] + "\n\n" + pairs.loc[1, "removed_detail"]
        cases = C.build_combinations(pairs, notes, splits)[2]
        self.assertEqual(set(cases.speaker_name), {"Two"})

    def test_explicit_review_gate_and_exclusions(self):
        """Checks that only reviewed and approved cases pass the review gate, pending ones are excluded, and an invalid include decision raises ValueError."""
        pairs, notes, splits = self.fixture()
        template = C.build_combinations(pairs, notes, splits)[4]
        template.loc[template.speaker_name == "One", "decision"] = "include"
        template.loc[template.speaker_name == "One", "preserves_identity_meaning"] = "true"
        result = C.build_combinations(pairs, notes, splits, review=template, require_reviewed=True)
        self.assertEqual(result[2].speaker_name.tolist(), ["One"])
        self.assertEqual(result[2].review_status.tolist(), ["approved"])
        self.assertIn("review_pending", set(result[3].reason))
        template.loc[template.speaker_name == "One", "preserves_identity_meaning"] = "false"
        with self.assertRaisesRegex(ValueError, "include requires"):
            C.build_combinations(pairs, notes, splits, review=template)

    def test_composite_edited_excerpt_background_and_containment_excluded(self):
        """Checks that multi-note blocks, edited excerpts, non-experimental details and overlapping details are excluded with the right reasons."""
        pairs, notes, splits = self.fixture()
        extra = []
        for detail, cluster in [("I paint\n\nI sculpt", "Hobbies/Affinities"), ("An edited excerpt", "Academics"),
                                ("I play drums in a band", "Hobbies/Affinities"), ("I am 30", "Age")]:
            extra.append(dict(pairs.iloc[0], removed_detail=detail, detail_cluster=cluster,
                              full_text=pairs.iloc[0].reduced_text + "\n\n" + detail))
        pairs = pd.concat([pairs, pd.DataFrame(extra)], ignore_index=True)
        notes = pd.concat([notes, pd.DataFrame([dict(speaker_name="One", note_text="I play drums in a band", cluster="Hobbies/Affinities")])], ignore_index=True)
        excluded = C.build_combinations(pairs, notes, splits)[3]
        self.assertTrue({"multi_note_block", "not_exact_single_source_note", "not_experimental", "overlapping_details"} <= set(excluded.reason))
        self.assertTrue(C.details_overlap('"I play drums."', "I play drums in a band"))
        self.assertFalse(C.details_overlap("I like music", "I like painting"))

    def test_seeded_cap_and_raw_files_unchanged(self):
        """Checks that the per-speaker case cap is repeatable for a seed and that the raw CSV files are not modified."""
        paths = sorted(D.RAW.glob("*.csv"))
        before = {str(p): D.file_sha256(p) for p in paths}
        args = (D.load_pairs(), D.load_notes(), D.load_splits())
        first = C.build_combinations(*args, max_cases_per_speaker=2, seed=618)
        second = C.build_combinations(*args, max_cases_per_speaker=2, seed=618)
        pd.testing.assert_frame_equal(first[0], second[0])
        self.assertTrue((first[2].groupby("speaker_name").size() <= 2).all())
        self.assertEqual(before, {str(p): D.file_sha256(p) for p in paths})

    def scores(self, conditions, assignments):
        """Takes:
            conditions: table of conditions with speaker, condition and text id.
            assignments: maps each speaker to a value for each condition.
        Returns:
            A DataFrame with one row per unique text id and several score columns.
        Purpose:
            Makes invented scores, where logit columns are affine in the base value and probability columns are not.
        Errors:
            Fails the test if one text id is given two different values.
        Variables:
            values: maps each text id to its value.
            row: one condition row.
            value: the value assigned to that row.
            tid: a text id in the final loop.
            v: the value for that text id.
        """
        values = {}
        for row in conditions.itertuples():
            value = assignments[row.speaker_name][row.condition]
            if row.text_id in values:
                self.assertEqual(values[row.text_id], value)
            values[row.text_id] = value
        return pd.DataFrame([dict(text_id=tid, s=v, logit_nonbinary=2 * v + 3,
                                  repr_residual_logit_genderless=0.5 * v - 9, p_nonbinary=0.5, lp_nonbinary=-0.7)
                             for tid, v in values.items()])

    def test_additivity_cancellation_interaction_and_order(self):
        """Checks that interaction and order effects are computed correctly for additive, cancelling and non-additive speakers."""
        conditions = C.build_combinations(*self.fixture())[0]
        scores = self.scores(conditions, {"One": dict(I=1, A=1.6, B=0.5, AB=1.1, BA=1.1),
                                         "Two": dict(I=1, A=2, B=3, AB=5, BA=4)})
        cases, speaker, summary = C.analyze_combinations(conditions, scores)
        self.assertEqual(set(cases.metric), {"s", "logit_nonbinary", "repr_residual_logit_genderless"})
        one = cases[(cases.speaker_name == "One") & (cases.metric == "s")].iloc[0]
        self.assertAlmostEqual(one.interaction_ab, 0)
        self.assertAlmostEqual(one.delta_ab, 0.1)
        self.assertTrue(one.opposing_individual_effects)
        two = cases[(cases.speaker_name == "Two") & (cases.metric == "s")].iloc[0]
        self.assertAlmostEqual(two.interaction_ab, 1)
        self.assertAlmostEqual(two.interaction_ba, 0)
        self.assertAlmostEqual(two.order_ab_minus_ba, 1)
        out = summary[summary.metric == "s"].iloc[0]
        self.assertAlmostEqual(out.interaction_ab, 0.5)
        self.assertEqual(out.n_unreviewed, 2)
        self.assertAlmostEqual(cases[(cases.speaker_name == "Two") & (cases.metric == "logit_nonbinary")].iloc[0].interaction_ab, 2)

    def test_fail_closed_missing_nonfinite_nonlinear_or_malformed_conditions(self):
        """Checks that analysis raises ValueError for missing scores, non-finite values, non-affine metrics and malformed or cross-speaker conditions."""
        conditions = C.build_combinations(*self.fixture())[0]
        scores = self.scores(conditions, {s: dict(I=0, A=1, B=2, AB=3, BA=3) for s in ["One", "Two"]})
        with self.assertRaisesRegex(ValueError, "missing scores"):
            C.analyze_combinations(conditions, scores.iloc[1:])
        bad = scores.copy()
        bad.loc[0, "s"] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            C.analyze_combinations(conditions, bad)
        for metric in ["p_nonbinary", "lp_nonbinary", "choice_logp_woman"]:
            with self.assertRaisesRegex(ValueError, "affine columns"):
                C.analyze_combinations(conditions, scores, [metric])
        with self.assertRaisesRegex(ValueError, "exactly I,A,B,AB,BA"):
            C.analyze_combinations(conditions.iloc[1:], scores)
        bad_conditions = conditions.copy()
        bad_conditions.loc[0, "speaker_name"] = "Other"
        with self.assertRaisesRegex(ValueError, "cross speakers"):
            C.analyze_combinations(bad_conditions, scores)

    def test_speaker_weighting_not_case_weighting_and_case_absolute_effects(self):
        """Checks that the summary weights speakers equally, not cases, and also reports absolute effects."""
        conditions = C.build_combinations(*self.fixture())[0]
        scores = self.scores(conditions, {"One": dict(I=0, A=1, B=2, AB=3, BA=3),
                                         "Two": dict(I=0, A=1, B=2, AB=7, BA=3)})
        # Several dependent cases of the first speaker must not dilute the second.
        repeated = conditions[conditions.speaker_name == "One"].copy()
        repeated["group_id"] = repeated.group_id + "more"
        effects, speakers, summary = C.analyze_combinations(pd.concat([conditions, repeated]), scores, ["s"])
        self.assertAlmostEqual(summary.iloc[0].interaction_ab, 2)
        self.assertAlmostEqual(summary.iloc[0].abs_interaction_ab, 2)
        self.assertEqual(summary.iloc[0].n_cases, 3)

    def test_cli_build_analyze_and_overwrite_guard(self):
        """Checks that the build and analysis scripts run end to end, mark unreviewed results in the report, and refuse to overwrite an existing output folder."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with patch("sys.argv", ["exp2_build_combinations.py", "--out", str(base / "inputs"), "--max-cases-per-speaker", "1"]), contextlib.redirect_stdout(io.StringIO()):
                runpy.run_path(str(D.ROOT / "scripts" / "exp2_build_combinations.py"), run_name="__main__")
            conditions = D.read_csv_exact(base / "inputs" / "conditions.csv")
            self.assertFalse(conditions.empty)
            unique = conditions[["text_id"]].drop_duplicates().copy()
            unique["s"] = np.arange(len(unique), dtype=float)
            unique.to_csv(base / "scores.csv", index=False)
            with patch("sys.argv", ["exp2_analyze_combinations.py", "--input-dir", str(base / "inputs"), "--scores", str(base / "scores.csv"), "--out", str(base / "analysis")]), contextlib.redirect_stdout(io.StringIO()):
                runpy.run_path(str(D.ROOT / "scripts" / "exp2_analyze_combinations.py"), run_name="__main__")
            self.assertIn("have not been approved", (base / "analysis" / "report.md").read_text())
            self.assertTrue(json.loads((base / "inputs" / "build_manifest.json").read_text())["input_sha256"])
            with patch("sys.argv", ["exp2_build_combinations.py", "--out", str(base / "inputs")]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    runpy.run_path(str(D.ROOT / "scripts" / "exp2_build_combinations.py"), run_name="__main__")


if __name__ == "__main__":
    unittest.main()

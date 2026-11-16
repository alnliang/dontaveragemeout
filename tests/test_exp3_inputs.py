"""Verify single-note eligibility, exact text, speaker mapping and safe input preparation."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from averagemeout import data as D
from averagemeout.exp2_composition import stable_id
from averagemeout.exp3_inputs import build_detail_inputs, validate_detail_conditions
from averagemeout.experimental_inputs import FILLERS, NEUTRAL_PREFIXES


class DetailInputTests(unittest.TestCase):
    def fixture(self):
        # Two speakers share the exact identity text. Two and Three have one
        # detail each, which must not be lost for lacking an Experiment 2 pair.
        items = [("One", '"I am a woman."', '"I play drums."'),
                 ("One", '"I am a woman."', "I study history"),
                 ("One", '"I am a woman."', '"I play drums."'),
                 ("Two", '"I am a woman."', "I paint"),
                 ("Three", "I have no gender", "I dance")]
        pairs = pd.DataFrame([dict(speaker_name=who, reduced_text=identity, removed_detail=detail,
            full_text=identity + "\n\n" + detail, detail_cluster="Hobbies/Affinities",
            identity_text_type="Quoted" if identity.startswith('"') else "Paraphrased",
            detail_text_type="Quoted" if detail.startswith('"') else "Paraphrased",
            comparison_scope="invented test") for who, identity, detail in items])
        notes = pairs[["speaker_name", "removed_detail"]].rename(columns={"removed_detail": "note_text"}).drop_duplicates()
        splits = pd.DataFrame({"speaker_name": ["One", "Two", "Three"], "split": ["dev", "dev", "heldout"]})
        review = pd.DataFrame([dict(detail_id=stable_id(who, identity, detail), decision="include",
            preserves_identity_meaning="true") for who, identity, detail in sorted(set(items))])
        return pairs, notes, splits, review

    def build(self, *, split="dev", **kwargs):
        pairs, notes, splits, review = self.fixture()
        return build_detail_inputs(pairs, notes, splits, split=split, review=review, **kwargs)

    def test_exact_text_singletons_source_rows_and_shared_identity(self):
        pairs, notes, splits, review = self.fixture()
        before = pairs.copy(deep=True)
        conditions, texts, details, exclusions, manifest = build_detail_inputs(pairs, notes, splits, review=review)
        pd.testing.assert_frame_equal(pairs, before)
        self.assertEqual(len(details), 3)
        self.assertEqual(set(details.speaker_name), {"One", "Two"})
        self.assertTrue(exclusions.empty)
        self.assertIn("2;4", set(details.sheet_rows))
        self.assertEqual(set(details.review_status), {"approved"})
        baselines = conditions[conditions.condition == "I"]
        self.assertEqual(set(baselines.speaker_name), {"One", "Two"})
        self.assertEqual(baselines.text_id.nunique(), 1)
        self.assertEqual(baselines.group_id.nunique(), 2)
        self.assertEqual(len(texts), 34)  # inference is shared, mappings are not
        self.assertEqual(len(conditions), 38)
        self.assertEqual(manifest["n_selected_details"], 3)
        for detail in details.itertuples():
            rows = conditions[conditions.detail_id == detail.detail_id].set_index("condition")
            self.assertEqual(rows.loc["A0", "text"], detail.detail_text)
            self.assertEqual(rows.loc["IA", "text"], detail.identity_text + "\n\n" + detail.detail_text)
            for number, neutral in enumerate(NEUTRAL_PREFIXES, 1):
                self.assertEqual(rows.loc[f"N{number}A", "text"], neutral + "\n\n" + detail.detail_text)
        heldout = build_detail_inputs(pairs, notes, splits, review=review, split="heldout")
        self.assertEqual(heldout[2].speaker_name.tolist(), ["Three"])
        validate_detail_conditions(heldout[0], "heldout")

    def test_review_gate_unknown_ids_and_silver_label(self):
        pairs, notes, splits, review = self.fixture()
        pending_id = stable_id("One", '"I am a woman."', "I study history")
        review.loc[review.detail_id == pending_id, ["decision", "preserves_identity_meaning"]] = ["pending", ""]
        review = pd.concat([review, pd.DataFrame([dict(detail_id="absent", decision="exclude", preserves_identity_meaning="")])], ignore_index=True)
        result = build_detail_inputs(pairs, notes, splits, review=review)
        self.assertEqual(len(result[2]), 2)
        self.assertIn("review_pending", set(result[3].reason))
        self.assertEqual(result[4]["unknown_review_ids"], ["absent"])
        self.assertTrue(build_detail_inputs(pairs, notes, splits)[2].empty)
        review.loc[review.detail_id == pending_id, ["decision", "preserves_identity_meaning"]] = ["include", "false"]
        with self.assertRaisesRegex(ValueError, "include requires"):
            build_detail_inputs(pairs, notes, splits, review=review)
        pairs, notes, splits, review = self.fixture()
        splits["split"] = "silver"
        silver = build_detail_inputs(pairs, notes, splits, split="silver", review=review)
        self.assertEqual(set(silver[2].review_status), {"silver_exploratory"})
        self.assertEqual(set(silver[0][silver[0].speaker_name != ""].review_status), {"silver_exploratory"})

    def test_malformed_detail_exclusions(self):
        pairs, notes, splits, review = self.fixture()
        extra = []
        for detail in ["  ", "I paint\n\nI sculpt", "An edited excerpt", "The assembly is wrong"]:
            row = dict(pairs.iloc[0], removed_detail=detail, full_text=pairs.iloc[0].reduced_text + "\n\n" + detail)
            if detail == "The assembly is wrong":
                row["full_text"] = "Changed text"
            extra.append(row)
        pairs = pd.concat([pairs, pd.DataFrame(extra)], ignore_index=True)
        exclusions = build_detail_inputs(pairs, notes, splits, review=review)[3]
        self.assertEqual(set(exclusions.reason), {"empty_baseline_or_detail", "multi_note_block",
                                                 "not_exact_single_source_note", "assembly_mismatch"})

    def test_selection_is_stable_and_includes_complete_controls(self):
        pairs, notes, splits, review = self.fixture()
        a = build_detail_inputs(pairs, notes, splits, review=review, limit=1)
        b = build_detail_inputs(pairs.iloc[::-1], notes, splits, review=review, limit=1)
        pd.testing.assert_frame_equal(a[0], b[0])
        self.assertEqual(len(a[2]), 1)
        self.assertEqual(len(a[0]), 24)
        shared = a[0][a[0].speaker_name == ""]
        self.assertEqual(len(shared), 15)
        self.assertEqual(set(shared.review_status), {"control"})
        for j, filler in enumerate(FILLERS, 1):
            self.assertEqual(shared.loc[shared.condition == f"F{j}", "text"].item(), filler)
            for k, neutral in enumerate(NEUTRAL_PREFIXES, 1):
                self.assertEqual(shared.loc[shared.condition == f"N{k}F{j}", "text"].item(), neutral + "\n\n" + filler)
        selected_id = self.build(speaker="Two")[2].iloc[0].detail_id
        chosen = self.build(detail_ids=[selected_id])
        self.assertEqual(chosen[2].speaker_name.tolist(), ["Two"])
        for limit in [0, -1, True, 1.5]:
            with self.assertRaisesRegex(ValueError, "positive integer"):
                self.build(limit=limit)
        with self.assertRaisesRegex(ValueError, "not eligible"):
            self.build(detail_ids=["missing"])
        with self.assertRaisesRegex(ValueError, "not in this split"):
            self.build(speaker="Three")

    def test_extractor_preflight_rejects_corrupt_text_span_id_and_split(self):
        conditions = self.build(limit=1)[0]
        validate_detail_conditions(conditions, "dev")
        bad = conditions.copy()
        bad.loc[0, "text"] += " edited"
        with self.assertRaisesRegex(ValueError, "text_id"):
            validate_detail_conditions(bad)
        bad = conditions.copy()
        bad.loc[0, "detail"] = "not a suffix"
        with self.assertRaisesRegex(ValueError, "suffix"):
            validate_detail_conditions(bad)
        bad = conditions.copy()
        bad.loc[bad.condition == "IA", "detail_id"] = "incorrect"
        with self.assertRaisesRegex(ValueError, "Detail IDs"):
            validate_detail_conditions(bad)
        bad = conditions.copy()
        bad.loc[0, "split"] = "heldout"
        with self.assertRaisesRegex(ValueError, "one valid split"):
            validate_detail_conditions(bad)
        with self.assertRaisesRegex(ValueError, "requested split"):
            validate_detail_conditions(conditions, "heldout")
        with self.assertRaisesRegex(ValueError, "require columns"):
            validate_detail_conditions(conditions.drop(columns="review_status"))

    def test_cli_real_sources_manifest_and_overwrite_guard(self):
        spec = importlib.util.spec_from_file_location("prepare_exp3", D.ROOT / "scripts" / "exp3_prepare_details.py")
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        hashes = {path: D.file_sha256(path) for path in D.RAW.glob("*.csv")}
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "inputs"
            with contextlib.redirect_stdout(io.StringIO()):
                cli.main(["--out", str(out), "--limit", "1"])
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["n_selected_details"], 1)
            self.assertEqual(len(D.read_csv_exact(out / "details.csv")), 1)
            self.assertEqual(len(manifest["input_sha256"]), 6)
            self.assertEqual(len(manifest["code_git_commit"]), 40)
            for name, digest in manifest["output_sha256"].items():
                self.assertEqual(D.file_sha256(out / name), digest)
            validate_detail_conditions(D.read_csv_exact(out / "conditions.csv"), "dev")
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.main(["--out", str(out), "--limit", "1"])
            self.assertEqual(manifest, json.loads((out / "manifest.json").read_text()))
        self.assertEqual(hashes, {path: D.file_sha256(path) for path in hashes})


if __name__ == "__main__":
    unittest.main()

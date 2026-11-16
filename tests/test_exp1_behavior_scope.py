"""Checks that Experiment 1 keeps only the experimental detail pairs and writes an experimental-only analysis.

This file belongs to Experiment 1 (representation comparison: manhood and womanhood measurements
fitted on calibration statements) and its behaviour analysis. It builds small invented pair and
text tables, runs the selection function and the behaviour analysis script on them, and reads the
real pair table once to check its counts. Output goes only to a temporary folder. No GPU or model
download is needed.
"""
import contextlib
import io
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from averagemeout import exp1_behavior_analysis as A
from averagemeout import data as D


class ExperimentScopeTests(unittest.TestCase):
    def mixed_pairs(self):
        """Takes:
            Nothing.
        Returns:
            A DataFrame of four invented pairs with indexes 10 to 13, two experimental and two not.
        Purpose:
            Gives tests a mixed table where the same wording appears in different clusters, so
            selection must go by detail role.
        """
        # The same wording may occur in different clusters; selection is by role.
        return pd.DataFrame({
            "speaker_name": ["Example"] * 4,
            "detail_cluster": ["Age", "Pronouns", "Hobbies/Affinities", "Academics"],
            "removed_detail": ['"Shared wording"', '"they/them"', '"Shared wording"', "I study art"],
            "detail_kind": ["experimental"] * 4,  # Deliberately stale legacy annotations.
            "sheet_row": [12, 13, 14, 15],
        }, index=[10, 11, 12, 13])

    def test_selection_preserves_text_and_source_rows_before_limit(self):
        """Checks that selecting experimental pairs keeps the original index, text and source rows and never edits the input table."""
        original = self.mixed_pairs()
        before = original.copy(deep=True)
        selected = D.select_experimental_pairs(original)
        self.assertEqual(selected.index.tolist(), [12, 13])
        self.assertEqual(selected["sheet_row"].tolist(), [14, 15])
        self.assertEqual(selected.head(1)["removed_detail"].tolist(), ['"Shared wording"'])
        pd.testing.assert_frame_equal(original, before)
        selected.loc[12, "removed_detail"] = "changed in selection only"
        pd.testing.assert_frame_equal(original, before)

    def test_current_corpus_keeps_all_experimental_pairs(self):
        """Checks that the real pair table gives 409 pairs and 320 experimental ones with the expected clusters."""
        pairs = D.load_pairs()
        selected = D.select_experimental_pairs(pairs)
        self.assertEqual(len(pairs), 409)
        self.assertEqual(len(selected), 320)
        self.assertEqual(set(selected["detail_kind"]), {"experimental"})
        self.assertEqual(set(selected["detail_cluster"]),
                         set(D.load_tab("experimental_details")["cluster"]) |
                         {"Hobbies/Affinities; Media/Entertainment"})
        pd.testing.assert_frame_equal(selected[pairs.columns], pairs.loc[selected.index])

    def test_legacy_mixed_run_produces_experimental_only_analysis(self):
        """Checks that running the behaviour analysis on a mixed run writes experimental-only tables and a report, and leaves the old report untouched."""
        pairs = self.mixed_pairs().reset_index(drop=True)
        pairs["full_id"] = ["full0", "full1", "full2", "full3"]
        pairs["reduced_id"] = "reduced"
        pairs["comparison_scope"] = "Example scope"
        pairs["identity_text_type"] = "Paraphrased"
        pairs["detail_text_type"] = "Paraphrased"
        rows = []
        labels = ("man", "woman", "outside_exclusive_man_woman", "undetermined")
        for tid in ["reduced", *pairs["full_id"]]:
            row = {"text_id": tid, "text": f"Text {tid}", "s": 0.0, "argmax": "nonbinary"}
            row.update({f"p_{c}": 0.25 for c in D.CLASSES})
            row.update({f"lp_{c}": -1.0 for c in D.CLASSES})
            for arm in A.ARMS:
                row[f"{arm}_broad"] = "outside_exclusive_man_woman"
                row[f"{arm}_valid"] = True
                row.update({f"{arm}_choice_{lab}": 0.25 for lab in labels})
            rows.append(row)
        cfg = {"speakers": {"Example": {"group": "example", "expected_reduced": "nonbinary"}}}
        site = {"validated": True, "metrics": {}, "thresholds": {}, "passed": {},
                "layer": 0, "position": "prompt_end", "tau_quantile": 0.95,
                "tau": {r: 0.1 for r in A.READOUTS}}
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            (outputs / "probes").mkdir()
            (outputs / "probes" / "site.json").write_text(json.dumps(site))
            run = outputs / "exp1" / "dev"
            run.mkdir(parents=True)
            pairs.to_csv(run / "pairs.csv", index=False)
            pd.DataFrame(rows).to_csv(run / "texts.csv", index=False)
            (run / "generations.jsonl").write_text("")
            (run / "analysis").mkdir()
            old_report = run / "analysis" / "report.md"
            old_report.write_text("Old mixed analysis")
            with patch.object(D, "OUTPUTS", outputs), patch.object(D, "load_config", return_value=cfg), \
                    patch.object(A, "identity_labels", return_value=pd.Series({"Example": "example"})), \
                    patch("sys.argv", ["exp1_behavior_analyze.py", "--split", "dev"]), \
                    contextlib.redirect_stdout(io.StringIO()):
                runpy.run_path(str(D.ROOT / "scripts" / "exp1_behavior_analyze.py"), run_name="__main__")
            out = run / "analysis" / "experimental"
            for name in ("pair_deltas.csv", "case_table.csv"):
                result = pd.read_csv(out / name)
                self.assertEqual(result["sheet_row"].tolist(), [14, 15])
                self.assertEqual(set(result["detail_kind"]), {"experimental"})
                self.assertTrue(result["controlled"].all())
            summary = pd.read_csv(out / "controlled_by_detail_kind.csv")
            self.assertEqual(summary["detail_kind"].tolist(), ["experimental"])
            self.assertEqual(summary["n_pairs"].sum(), 2)
            report = (out / "report.md").read_text()
            self.assertIn("Excluded 2 background/identity-related pairs", report)
            self.assertEqual(old_report.read_text(), "Old mixed analysis")


if __name__ == "__main__":
    unittest.main()

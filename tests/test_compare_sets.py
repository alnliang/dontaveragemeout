"""This file checks scripts/compare_sets.py, which compares the speaker sets in Experiment 1 and Experiment 2.
The script gives per-group intervals, reweights the silver set to the group mix of the gold set, and builds a table for each set and a joint table.
The tests use small made-up tables of four speakers in two groups and check the measure names, the counts and means, and the weights.
Nothing is read from or written to disk.
Names:
    mod: the compare_sets script loaded as a module.
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from test_experiment_runner import load_script

mod = load_script(Path(__file__).parents[1] / "scripts" / "compare_sets.py", "compare_sets")


class CompareSetsTests(unittest.TestCase):
    """Holds the tests of the set comparison tables."""
    def setUp(self):
        """Takes:
            Nothing.
        Returns:
            Nothing.
        Purpose:
            Builds the made-up Experiment 1 table, Experiment 2 table and speaker groups used by the tests.
        """
        self.exp1 = pd.DataFrame({"speaker_name": list("abcd"), "measurement": "axis_manhood_logit",
                                  "mean_delta": [1.0, 3.0, 10.0, 20.0], "mean_abs_delta": [1.0, 3.0, 10.0, 20.0]})
        self.exp2 = pd.DataFrame({"speaker_name": list("ab"), "metric": "s", "delta_a": [1.0, 2.0],
                                  "interaction_ab": [0.5, 0.5], "order_ab_minus_ba": [0.0, 0.2]})
        self.groups = pd.DataFrame({"speaker_name": list("abcd"), "group": ["X", "X", "Y", "Y"]})

    def test_long_tables_name_experiment_and_measure(self):
        """Checks that the long tables name each measure with its experiment, metric and column."""
        self.assertIn("exp1:axis_manhood_logit:mean_delta", set(mod.exp1_long(self.exp1)["measure"]))
        self.assertIn("exp2:s:interaction_ab", set(mod.exp2_long(self.exp2)["measure"]))

    def test_group_table_counts_and_means(self):
        """Checks that the group table gives the right speaker count and mean, and that the interval contains the mean."""
        t = mod.group_table(mod.exp1_long(self.exp1), self.groups, "dev")
        row = t[(t.group == "X") & (t.measure == "exp1:axis_manhood_logit:mean_delta")].iloc[0]
        self.assertEqual((row.n_speakers, row["mean"]), (2, 2.0))
        self.assertLessEqual(row.ci_low, 2.0)
        self.assertGreaterEqual(row.ci_high, 2.0)

    def test_reweighting_uses_gold_mix_not_silver_mix(self):
        """Checks that the reweighted silver mean uses the gold group weights and not the silver group counts."""
        long = mod.exp1_long(self.exp1)
        # silver has 1 X and 3 Y speakers; gold mix is 3 X : 1 Y
        silver = long.assign(speaker_name=long["speaker_name"] + "_s")
        groups = pd.DataFrame({"speaker_name": ["a_s", "b_s", "c_s", "d_s"], "group": ["X", "Y", "Y", "Y"]})
        r = mod.reweighted(silver, groups, {"X": 3, "Y": 1}, "silver", n=200)
        row = r[r.measure == "exp1:axis_manhood_logit:mean_delta"].iloc[0]
        self.assertAlmostEqual(row["mean"], 0.75 * 1.0 + 0.25 * ((3 + 10 + 20) / 3))
        self.assertEqual(row["set"], "silver_reweighted_to_gold")

    def test_pooled_counts_every_set_speaker_once_per_set(self):
        """Checks that the pooled table counts each speaker of each set once and labels the set as pooled gold and silver."""
        long = mod.exp1_long(self.exp1)
        t = mod.pooled({"dev": long, "silver": long}, {"dev": self.groups, "silver": self.groups})
        row = t[(t.group == "X") & (t.measure == "exp1:axis_manhood_logit:mean_delta")].iloc[0]
        self.assertEqual((row["set"], row.n_speakers, row["mean"]), ("pooled_gold_silver", 4, 2.0))


if __name__ == "__main__":
    unittest.main()

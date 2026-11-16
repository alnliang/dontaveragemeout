"""Checks the pronoun supporting condition for Experiment 1: its I / IA / P inputs and the per-narrator readout.

This file belongs to Experiment 1 (representation comparison: manhood and womanhood measurements
fitted on calibration statements). It reads the real pronoun input conditions for each data split
and runs the readout script on small invented score tables. Nothing is written to disk.
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from test_experiment_runner import load_script
from averagemeout.experimental_inputs import pronoun_conditions, unique_texts

mod = load_script(Path(__file__).parents[1] / "scripts" / "exp1_pronoun_readout.py", "exp1_pronoun_readout")


class PronounTests(unittest.TestCase):
    def test_real_inputs_have_three_unique_texts_per_narrator(self):
        """Checks that every narrator has exactly the I, IA and P conditions with three unique texts and that IA is I followed by P."""
        for split, n in (("dev", 5), ("heldout", 2), ("silver", 11)):
            c = pronoun_conditions(split)
            self.assertEqual(c.speaker_name.nunique(), n)
            self.assertEqual(len(c), 3 * n)
            self.assertEqual(set(c.condition), {"I", "IA", "P"})
            self.assertEqual(len(unique_texts(c)), 3 * n)
            for _, g in c.groupby("group_id"):
                t = g.set_index("condition").text
                self.assertEqual(t["IA"], f"{t['I']}\n\n{t['P']}")

    def test_readout_shift_is_ia_minus_i(self):
        """Checks that the readout reports each logit shift as the IA value minus the I value and keeps the P value."""
        cond = pd.DataFrame({"group_id": "g", "speaker_name": "a", "split": "dev", "condition": ["I", "IA", "P"],
                             "text_id": ["1", "2", "3"], "text": ["i", "ia", "p"]})
        scores = pd.DataFrame({"text_id": ["1", "2", "3"], "axis_manhood_logit": [1.0, 3.0, 0.5],
                               "axis_womanhood_logit": [2.0, 1.0, 0.0], "axis_difference_logit": [-1.0, 2.0, 0.5]})
        r = mod.readout(cond, scores).iloc[0]
        self.assertEqual((r.axis_manhood_logit_shift_IA_minus_I, r.axis_womanhood_logit_shift_IA_minus_I,
                          r.axis_manhood_logit_P), (2.0, -1.0, 0.5))


if __name__ == "__main__":
    unittest.main()

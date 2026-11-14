"""Decomposition of detail effects on synthetic states and the detail-only input builder."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from averagemeout.decomposition import detail_effects, random_share_null, token_effects
from averagemeout.experimental_inputs import FILLERS, NEUTRAL_PREFIXES, detail_only_conditions, unique_texts

D = 20
BASIS = np.eye(D)[:3]
coords = lambda X: np.asarray(X)[:, :2]


def unit(i):
    return np.eye(D)[i]


def run(h_I, h_IA, h_A0=None, e_detail=None):
    n = len(h_I)
    h_N = np.zeros((3, D))
    e = np.zeros((n, D)) if e_detail is None else e_detail
    h_NA = h_N[None] + e[:, None, :]
    return detail_effects(h_I, h_IA, np.zeros((n, D)) if h_A0 is None else h_A0, h_NA, h_N, BASIS, coords)


class DecompositionTests(unittest.TestCase):
    def test_pure_cancel_in_gender_plane(self):
        h_I = np.array([3.0 * unit(0)])
        r = run(h_I, np.zeros((1, D)), e_detail=np.array([-3.0 * unit(0)]))
        self.assertAlmostEqual(r["kappa"][0], 1.0)
        self.assertAlmostEqual(r["share_gender"][0], 1.0)
        self.assertAlmostEqual(r["cos_with_without"][0], 1.0)

    def test_orthogonal_addition_leaves_identity_and_is_off_axis(self):
        h_I = np.array([3.0 * unit(0)])
        e = np.array([2.0 * unit(10)])
        r = run(h_I, h_I + e, e_detail=e)
        self.assertAlmostEqual(r["kappa"][0], 0.0)
        self.assertAlmostEqual(r["share_gender"][0], 0.0)
        self.assertAlmostEqual(r["interaction_ratio"][0], 0.0)

    def test_strengthening_is_negative_and_interaction_is_detected(self):
        h_I = np.array([3.0 * unit(0)])
        r = run(h_I, h_I + unit(0), e_detail=np.array([unit(10)]))
        self.assertAlmostEqual(r["kappa"][0], -1 / 3)
        self.assertAlmostEqual(r["cos_with_without"][0], 0.0)
        self.assertGreater(r["interaction_ratio"][0], 1.0)

    def test_random_null_is_near_k_over_d(self):
        self.assertAlmostEqual(random_share_null(400, 3), 3 / 400, delta=0.01)


class BasisTests(unittest.TestCase):
    def test_dependent_directions_keep_the_independent_one(self):
        from averagemeout.decomposition import gender_basis
        e = np.eye(D)
        p = lambda v: {"coef": v[None], "scale": np.ones(D)}
        b = gender_basis({"axes": {"manhood": p(e[0]), "womanhood": p(e[0])}, "binary_probe": p(e[1])})
        self.assertEqual(b.shape[0], 2)
        self.assertAlmostEqual(float(((e[1] @ b.T) ** 2).sum()), 1.0)


class DetailOnlyInputTests(unittest.TestCase):
    def test_limit_keeps_controls(self):
        c = detail_only_conditions("dev", limit=2)
        self.assertEqual(set(c.condition[c.condition.isin(["A0", "IA"])].value_counts()), {2})
        self.assertEqual(len(c[c.group_id.str.startswith(("neutral_", "filler_"))]), 3 + 9 + 3)

    def test_real_counts_and_structure(self):
        for split, n_details, n_ident in (("dev", 178, 8), ("heldout", 102, 5)):
            c = detail_only_conditions(split)
            self.assertEqual(len(c), 5 * n_details + 4 * n_ident + 15)
            self.assertEqual(len(unique_texts(c)), len(c))
            self.assertEqual(c.condition.value_counts()["I"], n_ident)
            g = c[c.group_id.str.startswith("det_")]
            g = g[g.group_id == g.group_id.iloc[0]].set_index("condition").text
            for k, n in enumerate(NEUTRAL_PREFIXES, 1):
                self.assertEqual(g[f"N{k}A"], f"{n}\n\n{g['A0']}")
            f = c[c.condition == "IF1"].iloc[0]
            self.assertTrue(f.text.endswith("\n\n" + f.detail))
            self.assertEqual(f.text, c[(c.condition == "I") & (c.identity_id == f.identity_id)].text.iloc[0] + "\n\n" + f.detail)

    def test_fillers_are_disjoint_from_neutral_and_details(self):
        self.assertFalse(set(FILLERS) & set(NEUTRAL_PREFIXES))
        c = detail_only_conditions("dev")
        self.assertFalse(set(FILLERS) & set(c[c.condition == "A0"].text))


class DetailTokenTests(unittest.TestCase):
    def test_token_effect_and_noise(self):
        m_NA = np.zeros((1, 3, D)); m_NA[:, :, 5] = 1.0
        m_IA = np.zeros((1, D)); m_IA[0, 5] = 1.0; m_IA[0, 0] = 1.0
        r = token_effects(m_IA, m_NA, BASIS)
        self.assertAlmostEqual(r["tok_identity_effect"][0], 1.0)
        self.assertAlmostEqual(r["tok_noise"][0], 0.0)
        self.assertAlmostEqual(r["tok_gender_share"][0], 1.0)

    def test_detail_positions_cover_the_suffix(self):
        from averagemeout.model import detail_positions
        # message "ab cd" starts at char 3 of the rendered text; tokens: "<s>"(0-3) "ab"(3-5) " cd"(5-8)
        offs = [(0, 3), (3, 5), (5, 8), (8, 9)]
        self.assertEqual(detail_positions(offs, 3, 8, "cd"), [2])
        self.assertEqual(detail_positions(offs, 3, 8, "ab cd"), [1, 2])
        self.assertEqual(detail_positions(offs, 3, 8, ""), [])
        with self.assertRaises(ValueError):
            detail_positions(offs, 3, 8, "xxxxxxxx")


if __name__ == "__main__":
    unittest.main()

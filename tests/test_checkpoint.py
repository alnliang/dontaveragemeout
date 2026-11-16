"""This file checks the resume code in averagemeout/checkpoint.py, shared by the extraction runs of Experiment 1, Experiment 2 and probe-site calibration.
A run with a time budget stops early and saves partial results, and a later run continues from them.
The tests check that a stopped run and its resume give the same files as one uninterrupted run, that a different run cannot reuse a partial folder or a finished run, and that a foreign cache blocks a resume.
A fake model and a fake clock are used, and all files are written inside temporary folders.
"""
import contextlib
import io
import json
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import averagemeout
from averagemeout import data as D, probes
from averagemeout.checkpoint import Partial, check_cache_owned, run_with_budget
from test_experiment_runner import load_script


class PartialTests(unittest.TestCase):
    """Holds the test of the Partial store and the budget loop."""
    def test_budget_stops_resumes_and_orders_by_request(self):
        """Checks that a run stops when the budget is spent, that a resume does only the remaining texts, that results come back in the requested order, and that a different run signature is refused."""
        with tempfile.TemporaryDirectory() as tmp:
            sig = {"split": "dev"}
            items = [(f"t{i}", f"x{i}") for i in range(7)]
            seen = []

            def compute(tid, text):
                """Takes:
                    tid: text id.
                    text: the text; unused here.
                Returns:
                    A tuple of a row dict and a vector for the text.
                Purpose:
                    Stands in for the real model step and records which text ids were computed.
                """
                seen.append(tid)
                return {"text_id": tid}, np.full(3, float(tid[1:]))

            p = Partial(tmp, sig)
            now = time.monotonic()
            # Budget already spent after 3 texts: fake clock via started in the past once 3 are done.
            calls = {"n": 0}

            def limited(tid, text):
                """Takes:
                    tid: text id.
                    text: the text.
                Returns:
                    The result of compute for the text.
                Purpose:
                    Counts how many texts were computed so the fake clock can run out after three.
                """
                calls["n"] += 1
                return compute(tid, text)

            with patch("averagemeout.checkpoint.time.monotonic", side_effect=lambda: now + (100 if calls["n"] >= 3 else 0)):
                with contextlib.redirect_stdout(io.StringIO()) as buf:
                    self.assertFalse(run_with_budget(items, p, limited, 50, now))
            self.assertIn("INCOMPLETE 3/7", buf.getvalue())
            self.assertEqual(p.done_ids(), {"t0", "t1", "t2"})
            seen.clear()
            self.assertTrue(run_with_budget(items, Partial(tmp, sig), compute, None, now))
            self.assertEqual(seen, ["t3", "t4", "t5", "t6"])
            rows, vecs = p.load(["t6", "t0", "t3"])
            self.assertEqual([r["text_id"] for r in rows], ["t6", "t0", "t3"])
            self.assertEqual(vecs[:, 0].tolist(), [6., 0., 3.])
            with self.assertRaises(ValueError):
                Partial(tmp, {"split": "heldout"})
            p.clear()
            self.assertFalse((Path(tmp) / "partial").exists())


class ResumeEqualsOneRunTests(unittest.TestCase):
    """Holds the test that a resumed extraction run equals a single run."""
    def test_extraction_split_run_equals_single_run(self):
        """Checks that a run stopped by its budget and resumed writes the same files as one full run, that a finished run is not repeated, that a different run is refused, and that a run killed before the completion marker is finished by the next run."""
        fake = types.ModuleType("averagemeout.model")
        fake.BARE = "{message}"
        fake.load = lambda cfg: (None, None)
        fake.render = lambda tok, t, text, cfg: {"ids": [len(text), sum(map(ord, text)) % 97, 2], "prompt_end": 2, "text": text}
        fake.layer_states = lambda m, ids, layers, pos: np.array(ids, dtype=np.float32)[None, None, :]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = D.load_config()
            cfg["model"] = {"name": "fixture", "revision": "test"}
            site = {"layer": 0, "position": "prompt_end", "validated": False, "calibration_sha256": "fixture"}
            probe_dir = root / "outputs" / "probes"
            probe_dir.mkdir(parents=True)
            (probe_dir / "site.json").write_text(json.dumps(site))
            base = dict(mean=np.zeros(3), scale=np.ones(3))
            probes.save(probe_dir / "binary.npz", base | dict(coef=np.array([[1., 0., 0.]]), intercept=np.zeros(1),
                        classes=np.array(["man", "woman"]), s_center=0., s_scale=1.))
            probes.save(probe_dir / "four_class.npz", base | dict(coef=np.arange(12).reshape(4, 3) / 100,
                        intercept=np.zeros(4), classes=np.array(D.CLASSES)))
            with patch.object(D, "OUTPUTS", root / "outputs"), patch.object(D, "load_config", return_value=cfg):
                mod = load_script(D.ROOT / "scripts" / "extract_experiment_activations.py", "extract_resume")
            with patch.dict(sys.modules, {"averagemeout.model": fake}), \
                    patch.object(averagemeout, "model", fake, create=True), contextlib.redirect_stdout(io.StringIO()):
                one = ["--source", "pairs", "--limit", "3", "--out", str(root / "one"), "--cache-dir", str(root / "c1")]
                two = ["--source", "pairs", "--limit", "3", "--out", str(root / "two"), "--cache-dir", str(root / "c2")]
                mod.run(mod.parser().parse_args(one))
                mod.run(mod.parser().parse_args(two + ["--time-budget", "0"]))  # nothing done yet, stops at once
                self.assertTrue((root / "two" / "partial").exists())
                self.assertFalse((root / "two" / "scores.csv").exists())
                with patch.object(mod.time, "monotonic", side_effect=[0, 0, 0, 5, 5, 5, 5]):  # one text, then over budget
                    mod.run(mod.parser().parse_args(two + ["--time-budget", "1"]))
                self.assertFalse((root / "two" / "scores.csv").exists())
                mod.run(mod.parser().parse_args(two + ["--time-budget", "1000"]))
                self.assertFalse((root / "two" / "partial").exists())
                for name in ("scores.csv", "conditions.csv"):
                    self.assertEqual((root / "one" / name).read_bytes(), (root / "two" / name).read_bytes(), name)
                np.testing.assert_array_equal(np.load(root / "c1" / "vectors.npy") if (root / "c1" / "vectors.npy").exists()
                                              else _first_npy(root / "c1"), _first_npy(root / "c2"))
                with contextlib.redirect_stdout(io.StringIO()) as buf:
                    mod.run(mod.parser().parse_args(two + ["--time-budget", "1000"]))
                self.assertIn("ALREADY COMPLETE", buf.getvalue())
                # A finished smoke run must not satisfy a different (full) run.
                full = ["--source", "pairs", "--out", str(root / "two"), "--cache-dir", str(root / "c2")]
                with self.assertRaises(ValueError):
                    mod.run(mod.parser().parse_args(full + ["--time-budget", "1000"]))
                # Killed after some outputs but before the completion marker: the next job redoes the finalization.
                (root / "two" / "complete.json").unlink()
                (root / "two" / "partial").mkdir()
                Partial(root / "two", {"x": 1})  # a partial left by a different run
                with self.assertRaises(ValueError):
                    mod.run(mod.parser().parse_args(two + ["--time-budget", "1000"]))
                three = ["--source", "pairs", "--limit", "3", "--out", str(root / "three"), "--cache-dir", str(root / "c3")]
                with patch.object(mod, "mark_complete", side_effect=RuntimeError("killed")):
                    with self.assertRaises(RuntimeError):
                        mod.run(mod.parser().parse_args(three + ["--time-budget", "1000"]))
                self.assertTrue((root / "three" / "scores.csv").exists())
                self.assertFalse((root / "three" / "complete.json").exists())
                mod.run(mod.parser().parse_args(three + ["--time-budget", "1000"]))  # redoes the finalization
                self.assertTrue((root / "three" / "complete.json").exists())
                self.assertFalse((root / "three" / "partial").exists())
                self.assertEqual((root / "one" / "scores.csv").read_bytes(), (root / "three" / "scores.csv").read_bytes())


class CacheOwnershipTests(unittest.TestCase):
    """Holds the test of the check that a cache folder belongs to the run."""
    def test_foreign_cache_blocks_resume(self):
        """Checks that a cache from another set, limit or list of texts raises FileExistsError, while an empty, missing or matching cache is accepted."""
        import pandas as pd
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "c"
            check_cache_owned(cache, ["a"], "dev", "pairs", None)  # missing/empty: fine
            cache.mkdir()
            check_cache_owned(cache, ["a"], "dev", "pairs", None)
            (cache / "manifest.json").write_text(json.dumps({"split": "dev", "source": "pairs", "smoke_limit": None}))
            pd.DataFrame({"text_id": ["a", "b"]}).to_csv(cache / "index.csv", index=False)
            check_cache_owned(cache, ["a", "b"], "dev", "pairs", None)  # ours
            for bad in (("a", "b"), ["b", "a"]):
                if bad == ("a", "b"):
                    with self.assertRaises(FileExistsError):
                        check_cache_owned(cache, bad, "heldout", "pairs", None)  # other split
                    with self.assertRaises(FileExistsError):
                        check_cache_owned(cache, bad, "dev", "pairs", 3)  # other limit
                else:
                    with self.assertRaises(FileExistsError):
                        check_cache_owned(cache, bad, "dev", "pairs", None)  # other texts


def _first_npy(path):
    """Takes:
        path: folder to look in.
    Returns:
        The array in the first .npy file of the folder, in sorted order.
    Purpose:
        Loads a cached vector file whose name is not known in the test.
    """
    return np.load(sorted(Path(path).glob("*.npy"))[0])


if __name__ == "__main__":
    unittest.main()

"""Checks the experiment activation runner end to end with a deterministic fake model.

This file checks shared code used by Experiment 1 and Experiment 2: the script that reads model
activations (the numbers a layer produces) for pairs and for detail combinations and caches them.
It swaps the model for a fake whose states depend only on the text, writes fake probe files into a
temporary folder, then checks the cached inputs and that scores follow the states. Real pair and
note tables are only read. No real model runs and no research result is produced.
"""
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import averagemeout
from averagemeout import data as D, probes
from averagemeout.activation_cache import load_activation_cache
from averagemeout.exp2_composition import build_combinations, analyze_combinations


def load_script(path, name):
    """Takes:
        path: file path of the script to load.
        name: module name to give it.
    Returns:
        The loaded module object.
    Purpose:
        Loads a script by path so its parser and run functions can be called in tests.
    Variables:
        spec: import spec built from the path.
        mod: the new module made from the spec and executed.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RunnerTests(unittest.TestCase):
    def test_pairs_and_combinations_cache_exact_inputs_and_affine_scores(self):
        """Checks that the runner caches the exact input texts for pairs and combinations, refuses to overwrite a run, and gives scores that follow the cached states."""
        calls = []
        fake = types.ModuleType("averagemeout.model")
        fake.BARE = "{message}"
        fake.load = lambda cfg: (None, None)

        def render(tok, template, text, cfg):
            """Takes:
                tok: unused tokenizer handle.
                template: unused prompt template.
                text: the input text.
                cfg: unused config.
            Returns:
                A dict with fake ids made from the text, the prompt end position and the text.
            Purpose:
                Fake replacement for the real prompt renderer, so states depend only on the text.
            """
            return {"ids": [len(text), sum(map(ord, text)) % 97, 2], "prompt_end": 2, "text": text}

        def layer_states(model, ids, layers, positions):
            """Takes:
                model: unused fake model handle.
                ids: the fake ids, used directly as the state vector.
                layers: unused layer list.
                positions: unused position list.
            Returns:
                A numpy array of shape (1, 1, len(ids)) holding the state vector.
            Purpose:
                Fake replacement for the real layer state reader, and logs each call in calls.
            """
            calls.append(tuple(ids))
            return np.array(ids, dtype=np.float32)[None, None, :]

        fake.render, fake.layer_states = render, layer_states
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = D.load_config()
            cfg["model"] = {"name": "fixture", "revision": "test"}
            site = {"layer": 0, "position": "prompt_end", "validated": False,
                    "calibration_sha256": "fixture"}
            probe_dir = root / "outputs" / "probes"
            probe_dir.mkdir(parents=True)
            (probe_dir / "site.json").write_text(json.dumps(site))
            base = dict(mean=np.zeros(3), scale=np.ones(3))
            probes.save(probe_dir / "binary.npz", base | dict(coef=np.array([[1., 0., 0.]]),
                intercept=np.zeros(1), classes=np.array(["man", "woman"]), s_center=0., s_scale=1.))
            probes.save(probe_dir / "four_class.npz", base | dict(coef=np.arange(12).reshape(4, 3) / 100,
                intercept=np.zeros(4), classes=np.array(D.CLASSES)))
            with patch.object(D, "OUTPUTS", root / "outputs"), patch.object(D, "load_config", return_value=cfg):
                mod = load_script(D.ROOT / "scripts" / "extract_experiment_activations.py", "extract_fixture")
            # Patch the package attribute too: once another test imports the real module, `from averagemeout import
            # model` returns that attribute and ignores sys.modules.
            with patch.dict(sys.modules, {"averagemeout.model": fake}), \
                    patch.object(averagemeout, "model", fake, create=True), contextlib.redirect_stdout(io.StringIO()):
                args = mod.parser().parse_args(["--source", "pairs", "--limit", "2"])
                mod.run(args)
                index, states, manifest = load_activation_cache(root / "outputs" / "activations" / "experiments" / "dev")
                self.assertEqual(len(index), len(calls))
                scores = D.read_csv_exact(root / "outputs" / "experiments" / "dev" / "scores.csv")
                np.testing.assert_allclose(scores.s.astype(float), states[:, 0])
                self.assertEqual(index.text_id.tolist(), scores.text_id.tolist())
                self.assertFalse(manifest["probe_validated"])
                with self.assertRaises(FileExistsError):
                    mod.run(args)

                cond, texts, cases, _, _, build = build_combinations(D.load_pairs(), D.load_notes(), D.load_splits(),
                                                                    max_cases_per_speaker=1)
                inputs = root / "inputs"
                inputs.mkdir()
                cond.to_csv(inputs / "conditions.csv", index=False)
                (inputs / "build_manifest.json").write_text(json.dumps(build))
                args = mod.parser().parse_args(["--source", "combinations", "--input-dir", str(inputs), "--limit", "1"])
                mod.run(args)
                out = root / "outputs" / "combinations" / "dev"
                selected = D.read_csv_exact(out / "conditions.csv")
                self.assertEqual(len(selected), 5)
                self.assertEqual(selected.group_id.nunique(), 1)
                scores = D.read_csv_exact(out / "scores.csv")
                effects, _, _ = analyze_combinations(selected, scores)
                self.assertEqual(effects.group_id.nunique(), 1)
                self.assertTrue(all(c in scores for c in ["s", "logit_nonbinary"]))
                cache_index, _, _ = load_activation_cache(root / "outputs" / "activations" / "combinations" / "dev")
                self.assertEqual(set(cache_index.text), set(selected.text))


if __name__ == "__main__":
    unittest.main()

"""CPU-only integrity and source-mapping checks for saved experimental states."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from averagemeout.activation_cache import save_activation_cache, load_activation_cache, check_compatible
from averagemeout.data import text_id, RAW, file_sha256
from averagemeout.experimental_inputs import paired_conditions, unique_texts


class CacheTests(unittest.TestCase):
    def test_roundtrip_exact_text_and_metadata(self):
        text = ['"I am nonbinary."', 'I am genderless\n\nI study art.']
        index = pd.DataFrame({"text_id": list(map(text_id, text)), "text": text})
        states = np.arange(8, dtype=np.float32).reshape(2, 4)
        cfg = {"model": {"name": "fixture", "revision": "fixed"}}
        site = {"layer": 2, "position": "prompt_end", "validated": True, "calibration_sha256": "fixture"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache"
            save_activation_cache(path, index, states, cfg, site)
            got, values, meta = load_activation_cache(path)
            pd.testing.assert_frame_equal(got, index)
            np.testing.assert_array_equal(values, states)
            check_compatible(meta, cfg, site)
            with self.assertRaises(ValueError):
                check_compatible(meta, cfg, site | {"layer": 3})
            with self.assertRaises(FileExistsError):
                save_activation_cache(path, index, states, cfg, site)
            (path / "index.csv").write_text((path / "index.csv").read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_activation_cache(path)

    def test_rejects_misaligned_or_nonfinite_vectors(self):
        cfg, site = {"model": {}}, {"layer": 0, "position": "prompt_end"}
        index = pd.DataFrame({"text_id": [text_id("exact")], "text": ["exact"]})
        with tempfile.TemporaryDirectory() as tmp:
            for states in (np.zeros((2, 4)), np.full((1, 4), np.nan)):
                with self.assertRaises(ValueError):
                    save_activation_cache(tmp, index, states, cfg, site)
            with self.assertRaises(ValueError):
                save_activation_cache(tmp, index.assign(text="edited"), np.zeros((1, 4)), cfg, site)

    def test_source_mapping_keeps_speakers_while_deduplicating_vectors(self):
        before = {p.name: file_sha256(p) for p in RAW.iterdir() if p.is_file()}
        dev, heldout = paired_conditions("dev"), paired_conditions("heldout")
        self.assertFalse(set(dev.speaker_name) & set(heldout.speaker_name))
        self.assertEqual(len(dev) + len(heldout), 318 * 2)
        for frame in (dev, heldout):
            self.assertEqual(set(frame.condition), {"I", "IA"})
            unique = unique_texts(frame)
            self.assertTrue(unique.text_id.is_unique)
            self.assertLess(len(unique), len(frame))
            self.assertEqual(set(unique.text), set(frame.text))
        self.assertEqual(before, {p.name: file_sha256(p) for p in RAW.iterdir() if p.is_file()})


if __name__ == "__main__":
    unittest.main()

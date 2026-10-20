"""Shared provenance checks for the explicit two-axis comparison."""
import json
from pathlib import Path

from averagemeout import probes
from averagemeout.data import CALIBRATION, file_sha256, load_config


def frozen_site(cfg, probe_dir):
    """Reuse the original frozen site; never reselect it on the new test set."""
    probe_dir = Path(probe_dir)
    paths = {"site": probe_dir / "site.json", "binary_probe": probe_dir / "binary.npz",
             "original_probe_config": probe_dir / "config.yaml"}
    site = json.loads(paths["site"].read_text(encoding="utf-8"))
    if site.get("position") != "prompt_end" or int(site["layer"]) < 0:
        raise ValueError("The axis comparison requires a frozen prompt_end layer")
    if load_config(str(paths["original_probe_config"].resolve()))["model"] != cfg["model"]:
        raise ValueError("Frozen probe and requested model configurations differ")
    if site.get("calibration_sha256") != file_sha256(CALIBRATION):
        raise ValueError("Original calibration changed since site selection")
    return site, probes.load(paths["binary_probe"]), {
        name: file_sha256(path) for name, path in paths.items()}

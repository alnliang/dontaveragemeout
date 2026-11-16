"""Checks that Experiment 1 reuses the original frozen probe site and calibration file.

This is shared code for Experiment 1 (representation comparison: manhood and womanhood
measurements fitted on calibration statements). A probe is a small model trained on the
numbers the network holds for a text at one layer (its activations); the site is that layer plus the token position, and
frozen means it was chosen once earlier and is never chosen again. It reads the saved site and probe files from
a probe folder, and returns the site, the loaded probe and a file-hash record.
"""
import json
from pathlib import Path

from averagemeout import probes
from averagemeout.data import CALIBRATION, file_sha256, load_config


def frozen_site(cfg, probe_dir):
    """Takes:
        cfg: run configuration dict; its "model" entry must match the frozen probe's model.
        probe_dir: folder holding site.json, binary.npz and config.yaml of the original probe.
    Returns:
        Tuple (site dict, loaded binary probe, dict from the labels site, binary_probe and original_probe_config to each file's SHA-256 hash).
    Purpose:
        Reuses the original frozen site and never reselects it on the new test set.
    Errors:
        ValueError when the site is not a frozen prompt_end layer, the model differs, or the
        calibration file changed since site selection; each stops the run.
    Variables:
        paths: name to file path for the three frozen probe files.
        site: contents of site.json.
    """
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

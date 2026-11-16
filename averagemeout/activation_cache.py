"""Saves and loads cached model activations (the numbers one model layer produces for a text), one vector per exact text, with checks that they are intact.

This is shared code used by Experiment 1 (representation comparison) and Experiment 2 (detail combination). A cache is a folder with index.csv (the texts), states.npy (one activation vector per text) and
manifest.json (model, layer, position and file hashes). Large arrays live under outputs/activations/, which git ignores.
Loading refuses a cache whose files, hashes or shapes do not match, so text, model and layer are always explicit.
"""
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from averagemeout.data import ROOT, file_sha256, read_csv_exact, text_id


def validate_index(index):
    """Takes:
        index: a table of texts with text_id and text columns.
    Returns:
        Nothing.
    Purpose:
        Checks that the table is usable as a cache index.
    Errors:
        Raises ValueError if a column is missing, the table is empty, IDs repeat, or an ID does not match its text.
    """
    if not {"text_id", "text"}.issubset(index.columns):
        raise ValueError("Activation index needs text_id and exact text columns")
    if index.empty or not index["text_id"].is_unique:
        raise ValueError("Activation index must be nonempty with unique text IDs")
    if index["text"].map(text_id).tolist() != index["text_id"].tolist():
        raise ValueError("Text ID mismatch: do not normalize or edit cached text")


def cache_metadata(cfg, site):
    """Takes:
        cfg: the run config; its "model" entry is recorded.
        site: the chosen probe site (layer, position, calibration hash, validated flag).
    Returns:
        A dict of cache provenance fields.
    Purpose:
        Describes which model, layer and position a cache was made with.
    Errors:
        Raises ValueError if the site position is not the frozen prompt_end.
    """
    if site.get("position") != "prompt_end":
        raise ValueError("These experiments require the frozen prompt_end site")
    return {"schema_version": 1, "model": cfg["model"], "layer": int(site["layer"]),
            "position": "prompt_end", "prompt": "bare",
            "calibration_sha256": site.get("calibration_sha256"),
            "probe_validated": bool(site.get("validated", False))}


def check_compatible(manifest, cfg, site):
    """Takes:
        manifest: the manifest of a saved cache.
        cfg: the current run config.
        site: the current probe site.
    Returns:
        Nothing.
    Purpose:
        Confirms that a saved cache was made with the current model, layer, position and calibration.
    Errors:
        Raises ValueError naming the first field that differs.
    Variables:
        expected: the metadata the current settings would produce.
        key: the field being compared.
    """
    expected = cache_metadata(cfg, site)
    for key in ("schema_version", "model", "layer", "position", "prompt", "calibration_sha256"):
        if manifest.get(key) != expected[key]:
            raise ValueError(f"Activation cache does not match current {key}")


def save_activation_cache(directory, index, states, cfg, site, *, overwrite=False, extra=None):
    """Takes:
        directory: the folder to write the cache into.
        index: table of texts with text_id and text columns.
        states: array of activation vectors, one row per text.
        cfg: the run config.
        site: the chosen probe site.
        overwrite: allow writing into a folder that already has files.
        extra: optional extra metadata to add to the manifest.
    Returns:
        The manifest dict that was written.
    Purpose:
        Writes index, vectors and manifest, the manifest last, so readers can trust a cache that has one.
    Errors:
        Raises ValueError for a bad index, non-finite or wrongly shaped states, or extra keys that clash with
        provenance fields. Raises FileExistsError if the folder has files and overwrite is off.
    Variables:
        manifest: the provenance record being built.
        result: the output of the git command that finds the current commit.
        tmp: the temporary folder path name.
        temp: the same folder as a Path.
        name: a file name being moved into place.
    """
    directory = Path(directory)
    validate_index(index)
    states = np.asarray(states, dtype=np.float32)
    if states.ndim != 2 or len(states) != len(index) or not np.isfinite(states).all():
        raise ValueError("Expected finite raw activations of shape [n_texts, hidden_size]")
    if directory.exists() and any(directory.iterdir()) and not overwrite:
        raise FileExistsError(f"Cache exists: {directory}; choose another path or use --overwrite")
    directory.parent.mkdir(parents=True, exist_ok=True)
    manifest = cache_metadata(cfg, site)
    manifest.update(n_texts=len(index), hidden_size=states.shape[1], dtype=str(states.dtype))
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    manifest["git_commit"] = result.stdout.strip() if result.returncode == 0 else None
    if extra:
        if set(extra) & set(manifest):
            raise ValueError("Extra metadata cannot replace cache provenance")
        manifest.update(extra)
    # Write the manifest last. Readers verify both file hashes before using a cache.
    with tempfile.TemporaryDirectory(prefix=".activation-", dir=directory.parent) as tmp:
        temp = Path(tmp)
        index.to_csv(temp / "index.csv", index=False)
        np.save(temp / "states.npy", states, allow_pickle=False)
        manifest.update(index_sha256=file_sha256(temp / "index.csv"),
                        states_sha256=file_sha256(temp / "states.npy"))
        (temp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        directory.mkdir(parents=True, exist_ok=True)
        for name in ("index.csv", "states.npy", "manifest.json"):
            os.replace(temp / name, directory / name)
    return manifest


def load_activation_cache(directory):
    """Takes:
        directory: the cache folder to read.
    Returns:
        A tuple (index table, states array opened read-only, manifest dict).
    Purpose:
        Loads a cache after checking its schema, file hashes, shapes and values.
    Errors:
        Raises ValueError for an unsupported schema, a failed checksum, a shape mismatch, or non-finite values.
    Variables:
        manifest: the saved provenance record.
        name: a cache file name.
        key: the manifest key that holds that file's hash.
        index: the table of texts.
        states: the activation vectors.
    """
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported activation cache schema")
    for name, key in (("index.csv", "index_sha256"), ("states.npy", "states_sha256")):
        if file_sha256(directory / name) != manifest.get(key):
            raise ValueError(f"Activation cache checksum failed: {name}")
    index = read_csv_exact(directory / "index.csv")
    validate_index(index)
    states = np.load(directory / "states.npy", allow_pickle=False, mmap_mode="r")
    if states.shape != (len(index), manifest["hidden_size"]) or len(index) != manifest["n_texts"]:
        raise ValueError("Activation index/array shape mismatch")
    if not np.isfinite(states).all():
        raise ValueError("Activation cache contains nonfinite values")
    return index, states, manifest

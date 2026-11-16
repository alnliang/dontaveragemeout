"""Checks the probe training script for probe-site calibration (the site_ files).

This file checks that the script picks the best layer and position (the site) for the probes (small classifiers
fitted on activations, the numbers a model layer produces) on validation data, and leaves the test split unscored
until the test flag is given. It builds invented activations and a temporary config, runs the script twice, and
reads the reports it writes into a temporary folder. No model is needed.
"""
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import yaml

from averagemeout.data import CALIBRATION, CLASSES, ROOT, build_calibration, file_sha256, load_config


def load_script():
    """Takes:
        Nothing.
    Returns:
        The loaded module object for the site probe training script.
    Purpose:
        Loads the script by path so its main function can be called in tests.
    Variables:
        spec: import spec built from the script path.
        module: the new module made from the spec and executed.
    """
    spec = importlib.util.spec_from_file_location("site_train_probes", ROOT / "scripts" / "site_train_probes.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_val_pass_leaves_test_unscored_until_asked(tmp_path, monkeypatch):
    """Checks that the validation pass writes a report and no site or test predictions, and that the test pass runs only when asked and then writes the site and test predictions."""
    cfg = load_config()
    cfg["calibration"]["approved_sha256"] = file_sha256(CALIBRATION)   # independent of the file's approval state
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True))
    cal = build_calibration(cfg)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(len(cal), 3, 8)).astype(np.float32)
    labeled = cal["class"].isin(CLASSES).to_numpy()
    X[labeled, 1, cal.loc[labeled, "class"].map(CLASSES.index).to_numpy()] += 4.0
    act, out = tmp_path / "activations", tmp_path / "probes"
    act.mkdir()
    for pos in ("prompt_end", "message_end"):
        np.save(act / f"{pos}.npy", X)
    cal.assign(n_tokens=rng.integers(20, 40, len(cal))).to_csv(act / "index.csv", index=False)
    tp = load_script()
    monkeypatch.setattr(tp, "ACT", act)
    monkeypatch.setattr(tp, "OUT", out)

    monkeypatch.setattr(sys, "argv", ["site_train_probes", "--config", str(tmp_path / "cfg.yaml")])
    tp.main()
    report = json.loads((out / "val_report.json").read_text())
    assert report["layer"] == 1 and set(report["val_metrics"]) == set(report["thresholds"])
    assert not (out / "site.json").exists() and not (out / "test_predictions.csv").exists()

    monkeypatch.setattr(sys, "argv", ["site_train_probes", "--config", str(tmp_path / "cfg.yaml"), "--score-test"])
    tp.main()
    site = json.loads((out / "site.json").read_text())
    assert site["layer"] == 1 and set(site["metrics"]) == set(site["val_metrics"]) and isinstance(site["validated"], bool)
    assert set(site["tau"]) == {"s"} | {f"lp_{c}" for c in CLASSES} and len(site["git"]["commit"]) == 40
    assert len(pd.read_csv(out / "test_predictions.csv")) == (labeled & (cal["split"] == "test").to_numpy()).sum()

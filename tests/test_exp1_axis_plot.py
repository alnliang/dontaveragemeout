"""Check the optional plot pipeline with synthetic states, without model inference."""
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from averagemeout import exp1_identity_axes as axes
from averagemeout.data import file_sha256
from test_exp1_identity_axes import fixture

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("axis_plot_runner", ROOT / "scripts" / "exp1_plot_identity_axes.py")
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


@pytest.fixture
def saved_fit(tmp_path, monkeypatch):
    """Create a frozen synthetic fit and substitute only the disk input loader."""
    cal, states, binary = fixture()
    cal["review_status"] = "approved"
    cfg = {"model": {"name": "synthetic", "revision": "software-check"}}
    sources = {"synthetic_source": "fixed"}
    bundle = axes.fit_comparison(cal, states, binary, [.1])
    bundle["metadata"].update(schema_version=1, source_sha256=sources, model=cfg["model"],
                              synthetic_software_check=True)
    fit_dir = tmp_path / "fit"
    axes.save_bundle(fit_dir, bundle)
    monkeypatch.setattr(RUNNER, "load_config", lambda _: cfg)
    monkeypatch.setattr(RUNNER, "_inputs", lambda args, config: (cal, states, binary, {}, dict(sources)))
    return cal, states, fit_dir, sources


def test_plot_preserves_fit_uses_training_reference_and_keeps_splits_separate(saved_fit, tmp_path, monkeypatch):
    cal, states, fit_dir, _ = saved_fit
    before = {p.name: file_sha256(p) for p in fit_dir.iterdir()}
    used_lengths = []
    original_transform = axes.transform_view

    def recorded_transform(bundle, values, view):
        used_lengths.append(len(values))
        return original_transform(bundle, values, view)

    monkeypatch.setattr(axes, "transform_view", recorded_transform)
    out = tmp_path / "display"
    RUNNER.main(["--axis-dir", str(fit_dir), "--out", str(out)])
    assert used_lengths == [int(cal.split.isin(["train", "val"]).sum())]
    coordinates = pd.read_csv(out / "coordinates.csv")
    assert set(coordinates.split) == {"val"}
    assert set(coordinates.target) == set(axes.TARGETS)
    reference = json.loads((out / "reference.json").read_text())
    assert reference["reference_count"] == 5
    assert all(text_id.startswith("train-genderless-") for text_id in reference["reference_text_ids"])
    assert reference["synthetic_software_check"]
    assert (out / "axes.png").read_bytes().startswith(b"\x89PNG")
    assert "SYNTHETIC SOFTWARE CHECK" in (out / "axes.svg").read_text()
    for name, digest in reference["output_sha256"].items():
        assert file_sha256(out / name) == digest
    assert before == {p.name: file_sha256(p) for p in fit_dir.iterdir()}
    with pytest.raises(FileExistsError):
        RUNNER.main(["--axis-dir", str(fit_dir), "--out", str(out)])


def test_changed_fit_provenance_is_rejected(saved_fit, tmp_path, monkeypatch):
    cal, states, fit_dir, _ = saved_fit
    monkeypatch.setattr(RUNNER, "_inputs", lambda args, config: (cal, states, None, {}, {"changed": "input"}))
    out = tmp_path / "display"
    with pytest.raises(ValueError, match="changed since fitting"):
        RUNNER.main(["--axis-dir", str(fit_dir), "--out", str(out)])
    assert not out.exists()


def test_test_plot_requires_existing_frozen_evaluation(saved_fit, tmp_path, monkeypatch):
    _, _, fit_dir, _ = saved_fit

    def unexpected_inputs(*args):
        raise AssertionError("Test states should not be read yet")

    monkeypatch.setattr(RUNNER, "_inputs", unexpected_inputs)
    with pytest.raises(ValueError, match="frozen --score-test"):
        RUNNER.main(["--axis-dir", str(fit_dir), "--split", "test", "--out", str(tmp_path / "test")])

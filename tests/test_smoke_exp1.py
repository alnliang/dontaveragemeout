"""Software fixtures exercise the real numerical pipeline, not research validity."""
import json
import shutil
import sys
import types

import numpy as np
import pandas as pd
import pytest

import averagemeout
from averagemeout import data as D, identity_axes as A
from averagemeout.activation_cache import load_activation_cache
from averagemeout.axis_data import load_axis_calibration
from scripts import smoke_exp1 as S


def install_stub_model(monkeypatch, texts):
    """Expose the production extraction interface without torch/model downloads."""
    calls = {"load": [], "render": [], "states": []}
    fake = types.ModuleType("averagemeout.model")
    fake.BARE = "{message}"
    tok = object()
    model = types.SimpleNamespace(model=types.SimpleNamespace(layers=[None] * 32))

    def load(cfg):
        calls["load"].append(cfg)
        return tok, model

    def render(actual_tok, template, text, cfg):
        assert actual_tok is tok and template == "{message}"
        # Reject metadata, labels or decorated prompts rather than merely
        # checking that one familiar phrase is somewhere in a larger input.
        assert text == texts[len(calls["render"])]
        calls["render"].append(text)
        return {"ids": [len(calls["render"]) - 1, 77, 9], "prompt_end": 2}

    def layer_states(actual_model, ids, layers, positions):
        assert actual_model is model and layers == [28] and positions == [2]
        calls["states"].append((ids, layers, positions))
        return S.mock_states([texts[ids[0]]])[None, :, :]

    fake.load, fake.render, fake.layer_states = load, render, layer_states
    monkeypatch.setitem(sys.modules, "averagemeout.model", fake)
    monkeypatch.setattr(averagemeout, "model", fake, raising=False)
    return calls


@pytest.mark.parametrize("backend", ["mock", "model"])
def test_complete_smoke_pipeline_and_unchanged_research_inputs(tmp_path, monkeypatch, backend):
    monkeypatch.setattr(S, "OUTPUTS", tmp_path / "outputs")
    environments = []
    monkeypatch.setattr(S, "write_env", lambda out, cfg: environments.append(cfg))
    cal, conditions, index = S.load_fixtures()
    exact_inputs = cal.text.tolist() + index.text.tolist()
    calls = install_stub_model(monkeypatch, exact_inputs)
    before = {path: path.read_bytes() for path in (D.ROOT / "data").rglob("*") if path.is_file()}
    pending_before = (S.FIXTURES / "calibration.csv").read_bytes()
    args = S.parser().parse_args(["--backend", backend])
    report = S.run(args)
    out = tmp_path / "outputs" / "smoke" / f"exp1_{backend}"

    assert report["status"] == "PASS"
    assert report["accuracy_is_not_a_pass_criterion"] is True
    assert report["n_calibration_texts"] == 28
    assert report["n_pairs"] == 8
    assert report["n_fictional_speakers"] == 7
    assert report["n_unique_pair_texts"] == 15  # Reused baseline is extracted once.
    assert set(report["views"]) == set(A.VIEWS)
    assert json.loads((out / "smoke_report.json").read_text()) == report
    assert (out / "README.txt").read_text().startswith("SYNTHETIC SMOKE TEST ONLY")
    assert (S.FIXTURES / "calibration.csv").read_bytes() == pending_before
    assert all(path.read_bytes() == contents for path, contents in before.items())
    with pytest.raises(PermissionError, match="Unreviewed"):
        load_axis_calibration(S.FIXTURES / "calibration.csv")
    assert not {"speakers", "calibration", "validation"} & set(environments[0])
    assert environments[0]["smoke_only"] is True

    cached, states, manifest = load_activation_cache(out / "activations" / "pairs")
    assert cached.text.tolist() == index.text.tolist()
    assert states.shape == (15, 32) and np.isfinite(states).all()
    assert manifest["smoke_only"] is True and manifest["probe_validated"] is False
    bundle = A.load_bundle(out / "models")
    assert bundle["metadata"]["smoke_only"] is True
    assert bundle["metadata"]["original_probe_validated"] is False
    assert bundle["metadata"]["validation_status"] == "synthetic_smoke_only"
    scores = pd.read_csv(out / "scores.csv")
    assert scores.text.tolist() == index.text.tolist()
    effects = pd.read_csv(out / "scores_pair_effects.csv")
    assert effects.group_id.nunique() == 8
    assert np.isfinite(effects[["baseline_value", "full_value", "delta"]]).all().all()
    np.testing.assert_allclose(effects.delta, effects.full_value - effects.baseline_value)
    assert json.loads((out / "scores.provenance.json").read_text())["smoke_only"] is True
    for part in ("val", "test"):
        metrics = pd.read_csv(out / f"{part}_metrics.csv")
        assert set(metrics.loc[metrics.task == "identity_target", "view"]) == set(A.VIEWS)
        coordinates = pd.read_csv(out / f"{part}_coordinates.csv")
        unknown = coordinates.target.isin(("nonbinary_unspecified", "unspecified"))
        assert not coordinates.loc[unknown, "arrangement_evaluable"].any()
        assert coordinates.loc[unknown, "arrangement_correct"].isna().all()

    if backend == "mock":
        assert not any(calls.values())
        assert "NOT-AN-LLM" in manifest["model"]["name"]
        assert "n_tokens" not in cached
    else:
        assert len(calls["load"]) == 1
        assert calls["render"] == exact_inputs
        assert len(calls["states"]) == 43
        assert cached.n_tokens.eq("3").all()
    old_report = (out / "smoke_report.json").read_bytes()
    with pytest.raises(FileExistsError, match="already exists"):
        S.run(args)
    assert (out / "smoke_report.json").read_bytes() == old_report


def test_smoke_output_cannot_write_into_research_directories(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr(S, "extract_states", lambda *args: pytest.fail("Should reject before model work"))
    for path in (tmp_path / "outputs" / "probes", tmp_path / "outputs" / "smoke"):
        with pytest.raises(ValueError, match="new subdirectory"):
            S.run(S.parser().parse_args(["--out", str(path)]))
        assert not path.exists()
    with pytest.raises(ValueError, match="nonnegative"):
        S.run(S.parser().parse_args(["--layer", "-1"]))


@pytest.mark.parametrize("change,match", [
    ("source", "synthetic fixtures only"),
    ("full_text", "preserve the exact baseline"),
    ("approval", "unapproved"),
])
def test_fixture_corruption_is_rejected(tmp_path, monkeypatch, change, match):
    fixtures = tmp_path / "fixtures"
    shutil.copytree(S.FIXTURES, fixtures)
    monkeypatch.setattr(S, "FIXTURES", fixtures)
    filename = "calibration.csv" if change == "approval" else "pairs.csv"
    path = fixtures / filename
    frame = D.read_csv_exact(path)
    if change == "source":
        frame.loc[0, "source"] = "interview"
    elif change == "full_text":
        frame.loc[0, "full_text"] = "An edited identity baseline."
    else:
        frame.loc[0, "review_status"] = "approved"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match=match):
        S.load_fixtures()


def test_mock_vectors_are_stable_without_order_or_label_dependency():
    a, b = "A test string.", "A different test string."
    first = S.mock_states([a, b, a])
    reverse = S.mock_states([b, a])
    np.testing.assert_array_equal(first[0], first[2])
    np.testing.assert_array_equal(first[:2], reverse[::-1])
    assert not np.array_equal(first[0], first[1])

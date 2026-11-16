"""Prepared Experiment 3 extraction with an invented model, never research results.

The fake model uses one character per token so the expected end-of-prompt and
detail-token means can be checked without torch, downloaded weights or a GPU.
"""
import importlib.util
import json
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pytest

import averagemeout
from averagemeout import data as D, probes
from averagemeout.activation_cache import load_activation_cache
from averagemeout.exp2_composition import stable_id
from averagemeout.exp3_inputs import build_detail_inputs


ROOT = Path(__file__).resolve().parents[1]


def load_extractor():
    spec = importlib.util.spec_from_file_location(
        "exp3_extractor_fixture", ROOT / "scripts" / "extract_experiment_activations.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def extraction(tmp_path, monkeypatch):
    """Use the actual preparation builder and cache writer around a fake model."""
    speaker, identity, detail = "SYNTHETIC PERSON", "I am a woman.", "I play drums."
    pairs = pd.DataFrame([dict(speaker_name=speaker, reduced_text=identity, removed_detail=detail,
        full_text=identity + "\n\n" + detail, detail_cluster="Hobbies/Affinities",
        identity_text_type="Paraphrased", detail_text_type="Paraphrased",
        comparison_scope="invented software test")])
    notes = pd.DataFrame([dict(speaker_name=speaker, note_text=detail)])
    splits = pd.DataFrame([dict(speaker_name=speaker, split="dev")])
    review = pd.DataFrame([dict(detail_id=stable_id(speaker, identity, detail), decision="include",
                                preserves_identity_meaning="true")])
    conditions = build_detail_inputs(pairs, notes, splits, review=review)[0]
    condition_file = tmp_path / "prepared_conditions.csv"
    conditions.to_csv(condition_file, index=False)

    module = load_extractor()
    cfg = {"model": {"name": "synthetic-test-only", "revision": "none"}}
    site = {"layer": 2, "position": "prompt_end", "validated": False,
            "calibration_sha256": "synthetic-calibration"}
    probe_dir = tmp_path / "outputs" / "probes"
    probe_dir.mkdir(parents=True)
    (probe_dir / "site.json").write_text(json.dumps(site))
    base = dict(mean=np.zeros(3), scale=np.ones(3))
    probes.save(probe_dir / "binary.npz", base | dict(coef=np.array([[1., 0., 0.]]),
        intercept=np.zeros(1), classes=np.array(["man", "woman"]), s_center=0., s_scale=1.))
    probes.save(probe_dir / "four_class.npz", base | dict(coef=np.arange(12).reshape(4, 3) / 100,
        intercept=np.zeros(4), classes=np.array(D.CLASSES)))
    monkeypatch.setattr(module, "OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr(module, "load_config", lambda path: cfg)
    monkeypatch.setattr(module, "write_env", lambda *args: None)
    monkeypatch.setattr(module, "detail_only_conditions",
                        lambda *args, **kwargs: pytest.fail("Prepared inputs must not use the legacy builder"))

    fake = types.ModuleType("averagemeout.model")
    fake.BARE = "{message}"
    loaded, calls = [], []

    def load(config):
        loaded.append(config)
        return None, None

    def render(tokenizer, template, text, config):
        return {"ids": list(map(ord, text)) + [0], "prompt_end": len(text),
                "offsets": [(j, j + 1) for j in range(len(text))] + [(0, 0)],
                "message_start": 0, "message_stop": len(text)}

    def detail_positions(offsets, start, stop, suffix):
        return list(range(stop - len(suffix), stop)) if suffix else []

    def layer_states(model, ids, layers, positions):
        assert layers == [site["layer"]]
        calls.append((tuple(ids), tuple(positions)))
        return np.asarray([[[sum(ids) % 97, position, ids[position]] for position in positions]],
                          dtype=np.float32)

    fake.load, fake.render = load, render
    fake.detail_positions, fake.layer_states = detail_positions, layer_states
    monkeypatch.setitem(sys.modules, "averagemeout.model", fake)
    monkeypatch.setattr(averagemeout, "model", fake, raising=False)
    cache, out = tmp_path / "cache", tmp_path / "extraction"
    argv = ["--source", "detailonly", "--split", "dev", "--conditions-file", str(condition_file),
            "--cache-dir", str(cache), "--out", str(out)]
    return types.SimpleNamespace(module=module, cfg=cfg, site=site, conditions=conditions,
        conditions_file=condition_file, probe_dir=probe_dir, cache=cache, out=out, argv=argv,
        loaded=loaded, calls=calls, fake=fake)


def test_prepared_conditions_cache_exact_texts_and_detail_token_means(extraction):
    f = extraction
    f.module.run(f.module.parser().parse_args(f.argv))
    index, states, manifest = load_activation_cache(f.cache)
    token_index, token_states, token_manifest = load_activation_cache(f.cache.with_name("cache_detailtok"))
    assert len(f.loaded) == 1
    assert len(f.calls) == f.conditions.text_id.nunique() == len(index)
    pd.testing.assert_frame_equal(D.read_csv_exact(f.out / "conditions.csv"), f.conditions)
    pd.testing.assert_frame_equal(index, token_index)
    detail_of = dict(zip(f.conditions.text_id, f.conditions.detail))
    for position, row in index.iterrows():
        detail = detail_of[row.text_id]
        expected = [sum(map(ord, row.text)) % 97, len(row.text), 0]
        np.testing.assert_allclose(states[position], expected)
        if detail:
            expected_token = [expected[0], np.mean(np.arange(len(row.text) - len(detail), len(row.text))),
                              np.mean(list(map(ord, detail)))]
        else:
            expected_token = expected
        np.testing.assert_allclose(token_states[position], expected_token, rtol=1e-6)
        assert int(row.n_detail_tokens) == len(detail)
    assert manifest["position"] == "prompt_end"
    assert token_manifest["position"] == "detail_mean"
    for saved in (manifest, token_manifest):
        assert saved["site_sha256"] == D.file_sha256(f.probe_dir / "site.json")
        assert saved["probe_sha256"] == {
            name: D.file_sha256(f.probe_dir / f"{name}.npz") for name in ("four_class", "binary")}
        assert saved["conditions_sha256"] == D.file_sha256(f.out / "conditions.csv")
        assert saved["model"] == f.cfg["model"]
    run = json.loads((f.out / "run_manifest.json").read_text())
    assert run["build_manifest"]["source"] == "prepared_detail_conditions"
    assert run["build_manifest"]["conditions_sha256"] == D.file_sha256(f.conditions_file)
    assert (f.out / "complete.json").exists()
    assert not (f.out / "partial").exists()


@pytest.mark.parametrize("extra", [
    ["--source", "pairs"], ["--source", "combinations"], ["--source", "pronouns"],
    ["--limit", "1"], ["--input-dir", "unused"],
])
def test_incompatible_prepared_input_flags_fail_before_loading_any_model(tmp_path, monkeypatch, extra):
    module = load_extractor()
    monkeypatch.setattr(module, "load_config", lambda *args: pytest.fail("Invalid flags reached config/model setup"))
    args = module.parser().parse_args(["--source", "detailonly", "--conditions-file", "missing.csv"] + extra)
    with pytest.raises(ValueError, match="conditions-file requires"):
        module.run(args)


@pytest.mark.parametrize("change,match", [
    ("text", "text_id"), ("span", "suffix"), ("split", "requested split"),
    ("schema", "require columns"),
])
def test_bad_prepared_inputs_fail_before_model_load(extraction, monkeypatch, change, match):
    f = extraction
    conditions = f.conditions.copy()
    argv = list(f.argv)
    if change == "text":
        conditions.loc[0, "text"] += " changed"
    elif change == "span":
        conditions.loc[0, "detail"] = "not an exact suffix"
    elif change == "split":
        argv.extend(["--split", "heldout"])
    elif change == "schema":
        conditions = conditions.drop(columns="review_status")
    conditions.to_csv(f.conditions_file, index=False)
    monkeypatch.setattr(f.fake, "load", lambda *args: pytest.fail("Invalid input loaded the model"))
    with pytest.raises(ValueError, match=match):
        f.module.run(f.module.parser().parse_args(argv))
    assert not f.out.exists()
    assert not f.cache.exists()


def test_metadata_only_edit_invalidates_completed_run(extraction, monkeypatch):
    f = extraction
    args = f.module.parser().parse_args(f.argv + ["--time-budget", "1000"])
    f.module.run(args)
    original = (f.cache / "states.npy").read_bytes()
    # Exact texts stay the same; review metadata changes must still invalidate a resumed run.
    changed = f.conditions.copy()
    changed.loc[changed.speaker_name != "", "review_status"] = "unreviewed"
    changed.to_csv(f.conditions_file, index=False)
    monkeypatch.setattr(f.fake, "load", lambda *args: pytest.fail("Changed signature loaded the model"))
    with pytest.raises(ValueError, match="different settings"):
        f.module.run(args)
    assert (f.cache / "states.npy").read_bytes() == original

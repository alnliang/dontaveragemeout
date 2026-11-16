"""Checks the Experiment 1 identity-axis workflow end to end on invented fixture texts.

These tests belong to Experiment 1 (representation comparison: manhood and womanhood
measurements fitted on calibration statements). They run the axis extraction and analysis
scripts on a small fake model whose activations (the internal numbers a layer produces)
are made up, so no real model runs. Input is a temporary calibration table and fake probe
files (probes are small classifiers fitted on activations); output is temporary axis models,
score tables and caches. No repository data or real annotations are changed or approved.
"""
import importlib.util
import json
import sys
import types

import numpy as np
import pandas as pd
import pytest
import yaml

import averagemeout
from averagemeout import data as D, exp1_identity_axes as A, probes
from averagemeout.activation_cache import load_activation_cache, save_activation_cache
from averagemeout.exp1_axis_data import AXIS_TARGETS, RELATIONS_BY_TARGET


def script(name):
    """Takes:
        name: file stem of a script inside the repository scripts folder.
    Returns:
        The loaded module object for that script.
    Purpose:
        Loads a script by path so its parser and run functions can be called in tests.
    Variables:
        spec: import spec built from the script path.
        module: the new module made from the spec and executed.
    """
    spec = importlib.util.spec_from_file_location(
        f"axis_workflow_test_{name}", D.ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_fixture(root, monkeypatch):
    """Takes:
        root: temporary folder where all fixture files are written.
        monkeypatch: pytest tool used to swap the model module for a fake.
    Returns:
        A namespace holding the calibration table and paths, config, site, the fake
        state lookup, the call log, the loaded scripts and ready-made argument lists.
    Purpose:
        Builds disjoint wording families and a deterministic fake state extractor, and
        writes fake probe, config and site files.
    Variables:
        rows: calibration rows being built.
        state_by_text: maps each text to its fake activation vector.
        r: a relation label (affirmed, excluded or unspecified) in a comprehension.
        cal: the calibration table made from rows.
        cfg: the loaded config, edited to use the fixture model.
        site: the fake probe site record (layer and position).
        base: standardisation values shared by both fake probes.
        binary: parameters of the fake man-versus-woman probe.
        calls: log of the state vectors the fake model was asked for.
        fake: stand-in for the averagemeout.model module.
        extract: the axis calibration extraction script module.
        analysis: the axis analysis script module.
        cache: folder for the extraction cache.
        out: folder for the fitted axis models.
    """
    rows, state_by_text = [], {}
    for split in ("train", "val", "test"):
        for family in range(3):
            for target_index, target in enumerate(AXIS_TARGETS):
                manhood, womanhood = RELATIONS_BY_TARGET[target]
                text = (f"Unit-test fixture {split} family {family}. "
                        f"{manhood} manhood; {womanhood} womanhood. Meaning tag {target}.")
                rows.append(dict(text_id=D.text_id(text), text=text,
                    family=f"{split}-{family}", split=split, target=target,
                    manhood_relation=manhood, womanhood_relation=womanhood,
                    manhood_evidence=f"{manhood} manhood" if manhood != "unspecified" else "",
                    womanhood_evidence=f"{womanhood} womanhood" if womanhood != "unspecified" else "",
                    review_status="pending", source="unit_test_fixture"))
                vector = np.zeros(9, dtype=np.float32)
                vector[:2] = [{"affirmed": 1., "excluded": -1., "unspecified": 0.}[r]
                              for r in (manhood, womanhood)]
                vector[2 + target_index] = 2.
                vector += (family - 1) * .01
                state_by_text[text] = vector
    cal = pd.DataFrame(rows)
    calibration = root / "fixture_calibration.csv"
    cal.to_csv(calibration, index=False)
    cfg = D.load_config()
    cfg["model"] = {"name": "unit-test-fixture", "revision": "fixed"}
    cfg["probes"]["C"] = [.1]
    config = root / "config.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    probe_dir = root / "outputs" / "probes"
    probe_dir.mkdir(parents=True)
    (probe_dir / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    site = dict(layer=0, position="prompt_end", validated=False,
                calibration_sha256=D.file_sha256(D.CALIBRATION))
    (probe_dir / "site.json").write_text(json.dumps(site), encoding="utf-8")
    base = dict(mean=np.zeros(9), scale=np.ones(9))
    binary = base | dict(coef=np.array([[-1., 1., 0., 0., 0., 0., 0., 0., 0.]]),
        intercept=np.zeros(1), classes=np.array(["man", "woman"]), s_center=0., s_scale=2.)
    probes.save(probe_dir / "binary.npz", binary)
    probes.save(probe_dir / "four_class.npz", base | dict(coef=np.eye(4, 9),
        intercept=np.zeros(4), classes=np.array(D.CLASSES)))

    calls = []
    fake = types.ModuleType("averagemeout.model")
    fake.BARE = "{message}"
    fake.load = lambda cfg: (None, None)
    fake.render = lambda tok, template, text, cfg: {
        "ids": state_by_text[text], "prompt_end": 8}

    def layer_states(model, ids, layers, positions):
        """Takes:
            model: unused fake model handle.
            ids: the fake input, which here is already the state vector.
            layers: layer list, which must be [0].
            positions: position list, which must be [8].
        Returns:
            A numpy array of shape (1, 1, 9) holding the state vector.
        Purpose:
            Fake replacement for the real layer state reader, and logs each call.
        Errors:
            AssertionError if layers or positions are not the expected single values.
        """
        assert layers == [0] and positions == [8]
        calls.append(np.array(ids))
        return np.array(ids, dtype=np.float32)[None, None, :]

    fake.layer_states = layer_states
    monkeypatch.setitem(sys.modules, "averagemeout.model", fake)
    monkeypatch.setattr(averagemeout, "model", fake, raising=False)
    extract, analysis = script("exp1_extract_axis_calibration"), script("exp1_analyze_identity_axes")
    # Environment capture is unrelated to these invariants and would run pip.
    monkeypatch.setattr(extract, "write_env", lambda *args: None)
    monkeypatch.setattr(analysis, "write_env", lambda *args: None)
    cache, out = root / "axis_cache", root / "axis_models"
    extract_args = ["--config", str(config), "--calibration", str(calibration),
        "--probe-dir", str(probe_dir), "--cache-dir", str(cache)]
    analysis_args = ["--config", str(config), "--calibration", str(calibration),
        "--probe-dir", str(probe_dir), "--calibration-cache", str(cache), "--out", str(out)]
    return types.SimpleNamespace(cal=cal, calibration=calibration, cfg=cfg, config=config,
        probe_dir=probe_dir, site=site, state_by_text=state_by_text, calls=calls,
        extract=extract, analysis=analysis, cache=cache, out=out,
        extract_args=extract_args, analysis_args=analysis_args)


def approve_fixture(fixture):
    """Takes:
        fixture: the namespace made by make_fixture.
    Returns:
        A copy of the calibration table with every row marked approved.
    Purpose:
        Writes the approved table over the fixture calibration file to pass the review gate.
    """
    approved = fixture.cal.assign(review_status="approved")
    approved.to_csv(fixture.calibration, index=False)
    return approved


def conditions_and_states():
    """Takes:
        Nothing.
    Returns:
        A pair: a table of the five conditions (I, A, B, AB, BA) and an array of fake states.
    Purpose:
        Builds one case whose AB and BA states are the sum of the A and B changes, so
        interaction and order effects are exactly zero.
    Variables:
        identity: the base identity text.
        a: detail A text.
        b: detail B text.
        texts: the five condition texts.
        baseline: fake state of the identity alone.
        da: state change caused by detail A.
        db: state change caused by detail B.
        states: one fake state row per condition.
        conditions: the condition table.
        c: a condition name in the loop.
        t: the text of that condition in the loop.
    """
    identity, a, b = "Fixture identity description.", '"Fixture detail A."', "Fixture detail B."
    texts = [identity, identity + "\n\n" + a, identity + "\n\n" + b,
             identity + "\n\n" + a + "\n\n" + b, identity + "\n\n" + b + "\n\n" + a]
    baseline = np.arange(9, dtype=np.float32) / 8
    da, db = np.eye(9, dtype=np.float32)[0], np.eye(9, dtype=np.float32)[1] / 2
    states = np.stack([baseline, baseline + da, baseline + db,
                       baseline + da + db, baseline + da + db])
    conditions = pd.DataFrame(dict(group_id="fixture_case", speaker_name="fixture speaker",
        split="dev", condition=c, text_id=D.text_id(t), text=t, review_status="approved")
        for c, t in zip(("I", "A", "B", "AB", "BA"), texts))
    return conditions, states


def test_draft_review_frozen_test_and_experimental_cli_flow(tmp_path, monkeypatch):
    """Checks that draft extraction, review gating, frozen test scoring and the experimental scoring and extraction paths behave correctly in order."""
    f = make_fixture(tmp_path, monkeypatch)
    with pytest.raises(PermissionError, match="Unreviewed"):
        f.extract.run(f.extract.parser().parse_args(f.extract_args))
    assert not f.calls
    f.extract.run(f.extract.parser().parse_args(f.extract_args + ["--draft"]))
    index, states, manifest = load_activation_cache(f.cache)
    assert index.text.tolist() == f.cal.text.tolist()
    assert len(f.calls) == len(f.cal) == 63
    assert manifest["draft_extraction"] is True
    extracted_hash = manifest["axis_calibration_sha256_at_extraction"]
    original_state_bytes = (f.cache / "states.npy").read_bytes()
    with pytest.raises(PermissionError, match="Unreviewed"):
        f.analysis.main(f.analysis_args)
    assert not f.out.exists()

    # Review and a target-only correction reuse exactly the same model inputs.
    approved = approve_fixture(f)
    corrected = approved.index[(approved.split == "train") & (approved.target == "genderless")][0]
    approved.loc[corrected, "target"] = "other_gender"  # Both explicitly exclude both axes.
    approved.to_csv(f.calibration, index=False)
    with pytest.raises(FileNotFoundError, match="validation"):
        f.analysis.main(f.analysis_args + ["--score-test"])
    f.analysis.main(f.analysis_args)
    assert (f.cache / "states.npy").read_bytes() == original_state_bytes
    assert len(f.calls) == len(f.cal)  # Fitting never runs inference again.
    bundle = A.load_bundle(f.out)
    assert bundle["metadata"]["source_sha256"]["axis_calibration"] == D.file_sha256(f.calibration)
    assert bundle["metadata"]["source_sha256"]["axis_calibration"] != extracted_hash
    assert bundle["metadata"]["original_probe_validated"] is False
    assert not (f.out / "test_report.json").exists()
    coordinate_rows = pd.read_csv(f.out / "val_coordinates.csv")
    unknown = coordinate_rows.target.isin(("nonbinary_unspecified", "unspecified"))
    assert not coordinate_rows.loc[unknown, "arrangement_evaluable"].any()
    assert coordinate_rows.loc[unknown, "arrangement_correct"].isna().all()

    frozen = {p.name: p.read_bytes() for p in f.out.glob("*.npz")}
    with monkeypatch.context() as guard:
        guard.setattr(A, "fit_comparison", lambda *args, **kwargs: pytest.fail("Test evaluation refitted"))
        f.analysis.main(f.analysis_args + ["--score-test"])
    assert (f.out / "test_report.json").exists()
    assert frozen == {p.name: p.read_bytes() for p in f.out.glob("*.npz")}
    with pytest.raises(FileExistsError, match="not repeated"):
        f.analysis.main(f.analysis_args + ["--score-test"])
    with pytest.raises(FileExistsError, match="already exists"):
        f.analysis.main(f.analysis_args)

    # Cache-only scoring works for I/IA and all A/B/order conditions.
    conditions, experimental_states = conditions_and_states()
    cache = tmp_path / "experimental_cache"
    save_activation_cache(cache, conditions[["text_id", "text"]], experimental_states, f.cfg, f.site,
        extra={"site_sha256": D.file_sha256(f.probe_dir / "site.json"),
               "probe_sha256": {"binary": D.file_sha256(f.probe_dir / "binary.npz")}})
    pair_file = tmp_path / "pair_conditions.csv"
    pair = conditions.iloc[:2].copy()
    pair.loc[pair.condition == "A", "condition"] = "IA"
    pair.to_csv(pair_file, index=False)
    scores_file = tmp_path / "scored" / "scores.csv"
    f.analysis.main(["--out", str(f.out), "--activation-cache", str(cache),
        "--scores-out", str(scores_file), "--conditions", str(pair_file)])
    scores = pd.read_csv(scores_file)
    axis_columns = {"axis_manhood_logit", "axis_womanhood_logit", "axis_difference_logit"}
    assert axis_columns <= set(scores)
    assert scores.text.tolist() == conditions.text.tolist()
    paired = pd.read_csv(scores_file.with_name("scores_pair_effects.csv"))
    assert axis_columns <= set(paired.measurement)
    provenance = json.loads(scores_file.with_suffix(".provenance.json").read_text())
    assert provenance["axis_models"] == bundle["metadata"]["frozen_file_sha256"]
    assert provenance["conditions_sha256"] == D.file_sha256(pair_file)
    assert provenance["scores_sha256"] == D.file_sha256(scores_file)
    with pytest.raises(FileExistsError, match="already exist"):
        f.analysis.main(["--out", str(f.out), "--activation-cache", str(cache),
            "--scores-out", str(scores_file)])

    inputs = tmp_path / "combination_inputs"
    inputs.mkdir()
    conditions.to_csv(inputs / "conditions.csv", index=False)
    combination_out = tmp_path / "combination_analysis"
    combine = script("exp2_analyze_combinations")
    monkeypatch.setattr(sys, "argv", ["exp2_analyze_combinations", "--input-dir", str(inputs),
        "--scores", str(scores_file), "--out", str(combination_out)])
    combine.main()
    effects = pd.read_csv(combination_out / "case_effects.csv")
    assert axis_columns <= set(effects.metric)
    np.testing.assert_allclose(effects[["interaction_ab", "interaction_ba", "order_ab_minus_ba"]], 0, atol=1e-12)

    # Exercise the normal extraction CLI's --axis-bundle integration as well.
    f.state_by_text.update(zip(conditions.text, experimental_states))
    runner = script("extract_experiment_activations")
    monkeypatch.setattr(runner, "OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr(runner, "paired_conditions", lambda split, limit: pair)
    monkeypatch.setattr(runner, "write_env", lambda *args: None)
    runout, runcache = tmp_path / "run_scores", tmp_path / "run_cache"
    args = runner.parser().parse_args(["--config", str(f.config), "--axis-bundle", str(f.out),
        "--out", str(runout), "--cache-dir", str(runcache)])
    runner.run(args)
    run_scores = pd.read_csv(runout / "scores.csv")
    assert axis_columns <= set(run_scores)
    np.testing.assert_allclose(run_scores[list(sorted(axis_columns))], scores.iloc[:2][list(sorted(axis_columns))])
    run_manifest = json.loads((runout / "run_manifest.json").read_text())
    assert run_manifest["axis_models"] == bundle["metadata"]["frozen_file_sha256"]
    assert run_manifest["representation_models"] is None
    with pytest.raises(SystemExit):
        runner.parser().parse_args(["--axis-bundle", str(f.out), "--representation-bundle", "other"])


@pytest.mark.parametrize("change,match", [
    ("text", "texts differ"), ("site", "frozen probe site differ"),
    ("model", "current model"),
])
def test_axis_cache_rejects_changed_text_site_or_model(tmp_path, monkeypatch, change, match):
    """Checks that analysis refuses a cache when the texts, probe site or model differ from the current ones."""
    f = make_fixture(tmp_path, monkeypatch)
    f.extract.run(f.extract.parser().parse_args(f.extract_args + ["--draft"]))
    approved = approve_fixture(f)
    if change == "text":
        approved.loc[0, "text"] += " Changed input."
        approved.loc[0, "text_id"] = D.text_id(approved.loc[0, "text"])
        approved.to_csv(f.calibration, index=False)
    elif change == "site":
        changed = f.site | {"validated": True}
        (f.probe_dir / "site.json").write_text(json.dumps(changed), encoding="utf-8")
    else:
        changed = dict(f.cfg, model={"name": "different-fixture", "revision": "fixed"})
        f.config.write_text(yaml.safe_dump(changed), encoding="utf-8")
        (f.probe_dir / "config.yaml").write_text(yaml.safe_dump(changed), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        f.analysis.main(f.analysis_args)
    assert not f.out.exists()

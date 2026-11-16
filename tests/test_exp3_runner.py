"""End-to-end software checks on invented vectors, never research findings."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from averagemeout.activation_cache import save_activation_cache
from averagemeout.data import file_sha256, text_id
from averagemeout import exp1_identity_axes as axes


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("exp3_runner", ROOT / "scripts" / "exp3_analyze_details.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def _probe(weights, classes):
    coef = np.atleast_2d(np.asarray(weights, dtype=float))
    return {"mean": np.zeros(coef.shape[1]), "scale": np.ones(coef.shape[1]),
            "coef": coef, "intercept": np.zeros(coef.shape[0]), "classes": np.asarray(classes)}


def synthetic_run_files(root, *, split="dev", reviewed=True, tokens=False):
    """Write a complete tiny cache and fixed bundle, explicitly labeled synthetic."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    dimension = 3
    model = {"name": "synthetic-test-only", "revision": "none"}
    binary = _probe([-1, 1, 0], ["man", "woman"])
    bundle = {
        "projection": {"center": np.zeros(dimension), "direction": np.array([-1, 1, 0]) / np.sqrt(2),
                       "pca_components": np.eye(dimension)[:2]},
        "binary_probe": binary,
        "axes": {"manhood": _probe([1, 0, 0], ["excluded", "affirmed"]),
                 "womanhood": _probe([0, 1, 0], ["excluded", "affirmed"])},
        "models": {},
        "metadata": {"schema_version": 1, "comparison": "communicated_identity_two_axes",
                     "model": model, "layer": 2, "position": "prompt_end", "prompt": "bare",
                     "synthetic": True, "classes": list(axes.TARGETS),
                     "source_sha256": {"site": "synthetic-site"}},
    }
    for view in axes.VIEWS:
        width = 3 if view == "full" else (2 if view in {"semantic_2d", "generic_2d"} else 1)
        bundle["models"][view] = _probe(np.zeros((len(axes.TARGETS), width)), axes.TARGETS)
    axis_dir = root / "axes"
    axes.save_bundle(axis_dir, bundle)
    metadata_file = axis_dir / "metadata.json"
    metadata = json.loads(metadata_file.read_text())
    binary_hash = file_sha256(axis_dir / "binary.npz")
    metadata["source_sha256"]["binary_probe"] = binary_hash
    metadata_file.write_text(json.dumps(metadata))

    identity, detail = "I identify as a woman.", "I play football."
    neutral, filler = "I am writing about myself.", "I like popcorn."
    identity_id, detail_id = text_id(identity), "synthetic-detail"
    texts = {"I": identity, "IA": identity + "\n\n" + detail, "A0": detail,
             "N1A": neutral + "\n\n" + detail, "IF1": identity + "\n\n" + filler,
             "N1": neutral, "F1": filler, "N1F1": neutral + "\n\n" + filler}
    vectors = {"I": [0, 5, 0], "IA": [0, 3, 4], "A0": [0, 1, 4], "N1A": [0, 2, 4],
               "IF1": [0, 4, 0], "N1": [0, 1, 0], "F1": [0, 0, 0], "N1F1": [0, 1, 0]}
    rows = []
    for condition, text in texts.items():
        has_detail = condition in {"IA", "A0", "N1A"}
        has_identity = condition in {"I", "IA", "IF1"}
        is_case = has_detail or has_identity
        rows.append({"group_id": "synthetic-case", "speaker_name": "SYNTHETIC PERSON" if is_case else "",
                     "split": split, "condition": condition, "text_id": text_id(text), "text": text,
                     "identity_id": identity_id if has_identity else "",
                     "detail_id": detail_id if has_detail else "",
                     "detail": detail if has_detail else (filler if condition in {"IF1", "F1", "N1F1"} else
                                                          neutral if condition == "N1" else ""),
                     "review_status": ("approved" if reviewed else "unreviewed") if is_case else "control"})
    conditions = pd.DataFrame(rows)
    conditions_file = root / "conditions.csv"
    conditions.to_csv(conditions_file, index=False)
    index = conditions[["text_id", "text"]].copy()
    index["n_detail_tokens"] = [0 if row["condition"] == "I" else 3 for row in rows]
    states = np.asarray([vectors[row["condition"]] for row in rows], dtype=float)
    cfg = {"model": model}
    site = {"position": "prompt_end", "layer": 2, "validated": True, "calibration_sha256": "synthetic-calibration"}
    extra = {"source": "detailonly", "split": split, "site_sha256": "synthetic-site",
             "probe_sha256": {"binary": binary_hash}, "synthetic": True,
             "conditions_sha256": file_sha256(conditions_file)}
    cache = root / "prompt_cache"
    save_activation_cache(cache, index, states, cfg, site, extra=extra)
    token_cache = None
    if tokens:
        token_cache = root / "token_cache"
        # Reverse the row order: a correct implementation joins exact text IDs.
        save_activation_cache(token_cache, index.iloc[::-1].reset_index(drop=True), states[::-1] + 0.25,
                              cfg, site, extra=extra)
        mf = token_cache / "manifest.json"
        saved = json.loads(mf.read_text())
        saved["position"] = "detail_mean"
        mf.write_text(json.dumps(saved))
    return {"conditions": conditions_file, "activation_cache": cache,
            "axis_dir": axis_dir, "token_cache": token_cache, "out": root / "results"}


def arguments(paths, *extra):
    argv = ["--conditions", str(paths["conditions"]), "--activation-cache", str(paths["activation_cache"]),
            "--axis-dir", str(paths["axis_dir"]), "--out", str(paths["out"])]
    if paths["token_cache"]:
        argv.extend(["--token-cache", str(paths["token_cache"])])
    return runner.parser().parse_args(argv + list(extra))


def test_complete_synthetic_run_without_tokens(tmp_path):
    paths = synthetic_run_files(tmp_path)
    results = runner.run(arguments(paths))
    assert set(results) == {"scores", "effects", "speakers", "summary"}
    effect = results["effects"].iloc[0]
    assert effect["corrected_womanhood"] == pytest.approx(-1)
    assert effect["context_womanhood"] == pytest.approx(-2)
    assert effect["corrected_off_axis_norm"] == pytest.approx(4)
    report = (paths["out"] / "report.md").read_text()
    assert "SYNTHETIC SOFTWARE CHECK" in report
    assert "no --token-cache was supplied" in report
    provenance = json.loads((paths["out"] / "provenance.json").read_text())
    assert provenance["synthetic"] is True
    assert provenance["row_counts"]["effects"] == 1
    assert provenance["token_cache"] is None
    for name, digest in provenance["output_sha256"].items():
        assert file_sha256(paths["out"] / name) == digest


def test_token_cache_is_matched_by_text_not_row_order(tmp_path):
    paths = synthetic_run_files(tmp_path, tokens=True)
    results = runner.run(arguments(paths))
    assert "token_context_norm" in results["effects"]
    assert "Detail-token comparisons were included" in (paths["out"] / "report.md").read_text()


def test_first_case_report_keeps_only_its_speaker_and_shared_controls(tmp_path, monkeypatch):
    paths = synthetic_run_files(tmp_path)
    results = runner.run(arguments(paths))
    # A second speaker can have the same identity wording and therefore identity ID.
    other = results["scores"].query("condition == 'I'").copy()
    other["speaker_name"] = "OTHER PERSON"
    results["scores"] = pd.concat([other, results["scores"]], ignore_index=True)
    tables = []
    original = runner._markdown_table

    def record_table(frame, columns):
        tables.append(frame.copy())
        return original(frame, columns)

    monkeypatch.setattr(runner, "_markdown_table", record_table)
    runner.make_report(results, "dev", False, False, synthetic=True)
    assert set(tables[0]["speaker_name"]) == {"SYNTHETIC PERSON", ""}


def test_synthetic_token_cache_alone_marks_entire_report_synthetic(tmp_path):
    paths = synthetic_run_files(tmp_path, tokens=True)
    for path in (paths["activation_cache"] / "manifest.json", paths["axis_dir"] / "metadata.json"):
        data = json.loads(path.read_text())
        data["synthetic"] = False
        path.write_text(json.dumps(data))
    runner.run(arguments(paths))
    provenance = json.loads((paths["out"] / "provenance.json").read_text())
    assert provenance["synthetic"] is True
    assert "SYNTHETIC SOFTWARE CHECK" in (paths["out"] / "report.md").read_text()


def test_same_output_is_never_overwritten(tmp_path):
    paths = synthetic_run_files(tmp_path)
    runner.run(arguments(paths))
    original = (paths["out"] / "effects.csv").read_bytes()
    with pytest.raises(FileExistsError, match="already exists"):
        runner.run(arguments(paths))
    assert (paths["out"] / "effects.csv").read_bytes() == original


@pytest.mark.parametrize("key,value", [("layer", 9), ("position", "detail_mean"), ("site_sha256", "wrong-site")])
def test_mismatched_main_cache_is_rejected_before_output(tmp_path, key, value):
    paths = synthetic_run_files(tmp_path)
    mf = paths["activation_cache"] / "manifest.json"
    manifest = json.loads(mf.read_text())
    manifest[key] = value
    mf.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        runner.run(arguments(paths))
    assert not paths["out"].exists()


def test_changed_conditions_are_rejected(tmp_path):
    paths = synthetic_run_files(tmp_path)
    with paths["conditions"].open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="Conditions changed"):
        runner.run(arguments(paths))
    assert not paths["out"].exists()


def test_modified_cache_array_is_rejected(tmp_path):
    paths = synthetic_run_files(tmp_path)
    np.save(paths["activation_cache"] / "states.npy", np.ones((8, 3)))
    with pytest.raises(ValueError, match="checksum"):
        runner.run(arguments(paths))


def test_prompt_states_cannot_be_used_as_detail_token_states(tmp_path):
    paths = synthetic_run_files(tmp_path)
    paths["token_cache"] = paths["activation_cache"]
    with pytest.raises(ValueError, match="detail_mean"):
        runner.run(arguments(paths))


def test_legacy_token_provenance_needs_explicit_opt_in_and_is_reported(tmp_path):
    paths = synthetic_run_files(tmp_path, tokens=True)
    mf = paths["token_cache"] / "manifest.json"
    manifest = json.loads(mf.read_text())
    del manifest["site_sha256"]
    del manifest["probe_sha256"]
    mf.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="allow-legacy-token-provenance"):
        runner.run(arguments(paths))
    runner.run(arguments(paths, "--allow-legacy-token-provenance"))
    provenance = json.loads((paths["out"] / "provenance.json").read_text())
    assert provenance["unverified_legacy_token_fields"] == ["site_sha256", "probe_sha256"]
    assert "could not be verified" in (paths["out"] / "report.md").read_text()


def test_legacy_flag_never_allows_conflicting_token_hashes(tmp_path):
    paths = synthetic_run_files(tmp_path, tokens=True)
    mf = paths["token_cache"] / "manifest.json"
    manifest = json.loads(mf.read_text())
    manifest["site_sha256"] = "conflicting-site"
    mf.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="site_sha256"):
        runner.run(arguments(paths, "--allow-legacy-token-provenance"))


def test_unreviewed_inputs_need_explicit_opt_in(tmp_path):
    paths = synthetic_run_files(tmp_path, reviewed=False)
    with pytest.raises(ValueError, match="allow-unreviewed"):
        runner.run(arguments(paths))
    runner.run(arguments(paths, "--allow-unreviewed"))
    assert json.loads((paths["out"] / "provenance.json").read_text())["exploratory"]


def test_silver_always_labeled_exploratory(tmp_path):
    paths = synthetic_run_files(tmp_path, split="silver")
    with pytest.raises(ValueError, match="allow-unreviewed"):
        runner.run(arguments(paths))
    runner.run(arguments(paths, "--allow-unreviewed"))
    assert "machine-selected silver" in (paths["out"] / "report.md").read_text()


def test_mixed_splits_rejected(tmp_path):
    paths = synthetic_run_files(tmp_path)
    frame = pd.read_csv(paths["conditions"], keep_default_na=False)
    frame.loc[0, "split"] = "heldout"
    frame.to_csv(paths["conditions"], index=False)
    with pytest.raises(ValueError, match="one nonempty split"):
        runner.run(arguments(paths))


def test_changed_binary_probe_provenance_is_rejected(tmp_path):
    paths = synthetic_run_files(tmp_path)
    mf = paths["activation_cache"] / "manifest.json"
    manifest = json.loads(mf.read_text())
    manifest["probe_sha256"]["binary"] = "another-probe"
    mf.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="different binary probe"):
        runner.run(arguments(paths))

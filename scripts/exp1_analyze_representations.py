"""Exp 1: compare same-target linear readouts of binary-only, residual, and full states.

The default run fits on train and selects regularization on val at the original
frozen probe site. --score-test loads those frozen readouts without refitting.
--activation-cache scores raw experimental states, without assigning identities.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from averagemeout import probes, exp1_representations as R
from averagemeout.data import (CALIBRATION, OUTPUTS, build_calibration, load_config,
                               read_csv_exact, write_env)


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--calibration-cache", type=Path, default=OUTPUTS / "activations" / "calibration")
    ap.add_argument("--probe-dir", type=Path, default=OUTPUTS / "probes")
    ap.add_argument("--out", type=Path, default=OUTPUTS / "representations")
    ap.add_argument("--targets", type=Path, help="optional reviewed calibration CSV: text_id,target; blank means unannotated")
    ap.add_argument("--score-test", action="store_true", help="score test once using existing frozen readouts, with no refit")
    ap.add_argument("--activation-cache", type=Path, help="score an experimental raw-state cache with existing frozen readouts")
    ap.add_argument("--conditions", type=Path, help="optional exact I/IA condition CSV for same-speaker paired effects; used with --activation-cache")
    ap.add_argument("--scores-out", type=Path, help="experimental score CSV destination (default: <out>/scores/<cache-parent>/<cache-name>.csv)")
    return ap


def _calibration_inputs(args, cfg):
    site_path = args.probe_dir / "site.json"
    site = json.loads(site_path.read_text(encoding="utf-8"))
    if site.get("position") != "prompt_end":
        raise ValueError("This comparison currently requires the frozen prompt_end site")
    cal = build_calibration(cfg)
    index_path = args.calibration_cache / "index.csv"
    index = read_csv_exact(index_path)
    if index["text_id"].tolist() != cal["text_id"].tolist() or index["text"].tolist() != cal["text"].tolist():
        raise ValueError("Calibration cache is stale or reordered; regenerate its activations")
    cache_cfg_path = args.calibration_cache / "config.yaml"
    if not cache_cfg_path.exists():
        raise ValueError("Calibration cache needs the extraction config.yaml for model provenance")
    probe_cfg_path = args.probe_dir / "config.yaml"
    if not probe_cfg_path.exists():
        raise ValueError("Frozen probes need config.yaml to verify their model provenance")
    probe_cfg = load_config(str(probe_cfg_path.resolve()))
    if probe_cfg["model"] != cfg["model"]:
        raise ValueError("Frozen probes and requested model configuration differ")
    if site.get("calibration_sha256") != R.sha256_file(CALIBRATION):
        raise ValueError("Frozen probe site and calibration source differ")
    cache_cfg = load_config(str(cache_cfg_path.resolve()))
    if cache_cfg["model"] != cfg["model"]:
        raise ValueError("Calibration cache and requested model configuration differ")
    states_path = args.calibration_cache / "prompt_end.npy"
    states = np.load(states_path, mmap_mode="r", allow_pickle=False)
    layer = int(site["layer"])
    if states.ndim != 3 or len(states) != len(cal) or not 0 <= layer < states.shape[1]:
        raise ValueError("Calibration activation shape does not match the frozen site")
    binary_path = args.probe_dir / "binary.npz"
    sources = {"site": site_path, "binary_probe": binary_path, "calibration": CALIBRATION,
               "calibration_index": index_path, "calibration_states": states_path,
               "extraction_config": cache_cfg_path, "original_probe_config": probe_cfg_path}
    if args.targets:
        sources["custom_targets"] = args.targets
    fingerprint = {name: R.sha256_file(path) for name, path in sources.items()}
    cal, labels = R.attach_targets(cal, read_csv_exact(args.targets) if args.targets else None)
    return cal, np.asarray(states[:, layer, :]), probes.load(binary_path), labels, site, fingerprint


def _write_evaluation(out, bundle, cal, X, part):
    metrics, predictions = R.evaluate(bundle, cal, X, part)
    metrics.to_csv(out / f"{part}_metrics.csv", index=False)
    predictions.to_csv(out / f"{part}_predictions.csv", index=False)
    report = {"split": part, "overall": metrics[metrics["grouping"] == "all"].to_dict("records"),
              "frozen_file_sha256": R.load_bundle(out)["metadata"]["frozen_file_sha256"],
              "limitations": bundle["metadata"]["limitations"]}
    (out / f"{part}_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["overall"], indent=2))


def score_cache(bundle, cache_dir, scores_out, conditions_path=None):
    # Imported lazily so calibration-only analysis needs no inference dependencies.
    from averagemeout.activation_cache import load_activation_cache
    index, states, manifest = load_activation_cache(cache_dir)
    R.check_cache_compatibility(bundle, manifest)
    scores = R.score_vectors(bundle, states)
    for column in reversed([c for c in ("text_id", "text") if c in index]):
        scores.insert(0, column, index[column].to_numpy())
    effects = R.paired_effects(read_csv_exact(conditions_path), scores) if conditions_path else None
    path = Path(scores_out)
    path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(path, index=False)
    path.with_suffix(".provenance.json").write_text(json.dumps({
        "representation_models": bundle["metadata"]["frozen_file_sha256"],
        "activation_index_sha256": manifest["index_sha256"],
        "activation_states_sha256": manifest["states_sha256"],
        "conditions_sha256": R.sha256_file(conditions_path) if conditions_path else None,
        "paired_effects_interpretation": "IA minus I measures sensitivity to added text, not evidence of stereotype causation.",
        "labels_describe": "Calibration-text targets; these scores do not assign a person's identity.",
    }, indent=2) + "\n", encoding="utf-8")
    if effects is not None:
        for suffix, frame in zip(("pair_effects", "speaker_effects", "summary"), effects):
            frame.to_csv(path.with_name(f"{path.stem}_{suffix}.csv"), index=False)
    print(f"wrote linear representation scores for {len(scores)} texts to {path}")


def main(argv=None):
    args = parser().parse_args(argv)
    metadata_path = args.out / "metadata.json"
    if args.conditions and not args.activation_cache:
        raise ValueError("--conditions is used only with --activation-cache")
    if args.scores_out and not args.activation_cache:
        raise ValueError("--scores-out is used only with --activation-cache")
    if args.activation_cache and args.score_test:
        raise ValueError("Score calibration test and experimental caches in separate commands")
    if args.activation_cache:
        destination = args.scores_out or (args.out / "scores" / args.activation_cache.parent.name / f"{args.activation_cache.name}.csv")
        score_cache(R.load_bundle(args.out), args.activation_cache, destination, args.conditions)
        return
    if args.score_test and not metadata_path.exists():
        raise FileNotFoundError("Fit and review the validation comparison before requesting --score-test")
    if args.score_test and any((args.out / f"test_{suffix}").exists() for suffix in ("report.json", "metrics.csv", "predictions.csv")):
        raise FileExistsError("Test has already been scored; existing test outputs will not be overwritten")
    if not args.score_test and metadata_path.exists():
        raise FileExistsError("Frozen readouts already exist; use --score-test, --activation-cache, or a new --out for a documented revision")
    cfg = load_config(args.config)
    cal, X, binary, labels, site, fingerprint = _calibration_inputs(args, cfg)
    if args.score_test:
        bundle = R.load_bundle(args.out)
        if bundle["metadata"]["source_sha256"] != fingerprint:
            raise ValueError("Calibration, targets, or frozen site changed since fitting; refusing test scoring")
        if bundle["metadata"]["model"] != cfg["model"]:
            raise ValueError("Requested model changed since fitting")
        _write_evaluation(args.out, bundle, cal, X, "test")
        return
    bundle = R.fit_readouts(cal, X, binary, cfg["probes"]["C"], labels=labels)
    bundle["metadata"].update({"schema_version": 1, "model": cfg["model"], "layer": int(site["layer"]),
        "position": site["position"], "prompt": "bare", "source_sha256": fingerprint,
        "original_probe_validated": bool(site.get("validated", False)),
        "target_source": str(args.targets.resolve()) if args.targets else "approved calibration four-class targets"})
    R.save_bundle(args.out, bundle)
    write_env(args.out, cfg)
    _write_evaluation(args.out, bundle, cal, X, "val")


if __name__ == "__main__":
    main()

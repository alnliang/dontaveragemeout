"""Compare linear readouts of the same target built from binary-only, residual and full model states.

This is a fitting step of Experiment 1 (representation comparison: manhood and womanhood measurements fitted on calibration statements).
A readout is a linear probe: a simple weighted sum fitted on the model's internal activations at one layer.
The binary direction is the single direction in activation space used by the original man versus woman probe; the residual is everything left after removing that direction; full uses all of it.
It reads the calibration statements, their activation cache in outputs/activations/calibration and the frozen probe site in outputs/probes.
By default it fits on train, picks the regularization (the penalty that limits overfitting) on val, and writes results to outputs/representations.
The --score-test flag loads the frozen readouts and scores test once without refitting.
The --activation-cache flag scores a saved experimental activation cache and writes a scores CSV, without assigning identities.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from averagemeout import probes, exp1_representations as R
from averagemeout.data import (CALIBRATION, OUTPUTS, build_calibration, load_config,
                               read_csv_exact, write_env)


def parser():
    """Takes:
        Nothing.
    Returns:
        argparse.ArgumentParser with the command-line options of this script.
    Purpose:
        Defines the options for the calibration cache, probe folder, output folder, targets, test scoring and scoring of an experimental cache.
    Variables:
        ap: the argument parser being built.
    """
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
    """Takes:
        args: parsed command-line options.
        cfg: the loaded config dictionary.
    Returns:
        Tuple (cal, X, binary, labels, site, fingerprint): the calibration table, activations at the frozen layer, the binary probe, the target labels, the frozen site, and a dict of file hashes.
    Purpose:
        Loads the calibration, its cache and the frozen site, and checks that they all belong together before any fitting.
    Errors:
        ValueError when the site is not prompt_end, the cache is stale or reordered, the cache or probe folder lacks config.yaml, the probe, cache and request disagree on the model, the site and calibration differ, or the activation shape does not fit; each stops the run.
    Variables:
        site_path: path of the frozen site file.
        site: the frozen probe site.
        cal: the calibration statements.
        index_path: path of the cache's text index.
        index: the cache's text table.
        cache_cfg_path: path of the config stored with the cache.
        probe_cfg_path: path of the config stored with the probes.
        probe_cfg: that probe config.
        cache_cfg: that cache config.
        states_path: path of the cached activations.
        states: activations for all layers, memory-mapped.
        layer: the frozen layer number.
        binary_path: path of the binary probe file.
        sources: files whose hashes are recorded.
        fingerprint: hash of each source file.
        labels: target labels attached to the calibration.
    """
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
    """Takes:
        out: folder where the result files are written.
        bundle: the frozen fitted readouts and their metadata.
        cal: the calibration table.
        X: activation matrix, one row per calibration text.
        part: the split to evaluate ("val" or "test").
    Returns:
        Nothing.
    Purpose:
        Evaluates the readouts on one split, writes metrics, predictions and a JSON report, and prints the overall scores.
    Variables:
        metrics: table of scores per readout and grouping.
        predictions: table of per-text predictions.
        report: the summary dictionary saved as JSON.
    """
    metrics, predictions = R.evaluate(bundle, cal, X, part)
    metrics.to_csv(out / f"{part}_metrics.csv", index=False)
    predictions.to_csv(out / f"{part}_predictions.csv", index=False)
    report = {"split": part, "overall": metrics[metrics["grouping"] == "all"].to_dict("records"),
              "frozen_file_sha256": R.load_bundle(out)["metadata"]["frozen_file_sha256"],
              "limitations": bundle["metadata"]["limitations"]}
    (out / f"{part}_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["overall"], indent=2))


def score_cache(bundle, cache_dir, scores_out, conditions_path=None):
    """Takes:
        bundle: the frozen fitted readouts and their metadata.
        cache_dir: folder of the saved activation cache to score.
        scores_out: path of the scores CSV to write.
        conditions_path: optional CSV of exact I and IA conditions for paired effects; None skips them.
    Returns:
        Nothing.
    Purpose:
        Scores the cached activations with the frozen readouts and writes the scores, a provenance file and, if conditions are given, paired effect tables.
    Variables:
        index: the text table saved in the cache.
        states: the cached activation vectors.
        manifest: the cache's metadata record.
        scores: table of readout scores per text.
        column: an identifying column copied to the front of the scores.
        c: a candidate column name.
        effects: tuple of pair, speaker and summary effect tables, or None.
        path: the scores output path.
        suffix: the name of an effect table.
        frame: that effect table.
    """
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
    """Takes:
        argv: optional list of command-line arguments; None means use sys.argv.
    Returns:
        Nothing.
    Purpose:
        Runs one mode: score an experimental cache, score the frozen readouts on test, or fit on train and evaluate on val.
    Errors:
        ValueError when option combinations are invalid or when the calibration, targets, site or model changed since fitting; it stops the run.
        FileNotFoundError when --score-test is used before the readouts were fitted; it stops the run.
        FileExistsError when test outputs or fitted readouts already exist; it stops the run so frozen results are not overwritten.
    Variables:
        args: parsed options.
        metadata_path: path of the fitted readouts' metadata file.
        destination: where the experimental scores are written.
        cfg: the loaded config dictionary.
        cal: the calibration table.
        X: calibration activation matrix.
        binary: the original binary probe.
        labels: target labels for the calibration.
        site: the frozen probe site.
        fingerprint: hashes of the input files.
        bundle: the fitted or loaded readouts with metadata.
        suffix: a test output file name part.
    """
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

"""Fit and compare the two-axis (manhood and womanhood) hypothesis with fixed alternative views, and score saved activations with the frozen fit.

This is the main fitting step of Experiment 1 (representation comparison: manhood and womanhood measurements fitted on calibration statements).
It reads the reviewed axis-calibration file, the activation cache from exp1_extract_axis_calibration.py and the frozen probe site.
It fits on the train split, chooses the regularization (the penalty that limits overfitting) on the val split, and writes metrics, predictions,
arrangement checks and a report to outputs/identity_axes. The --score-test flag evaluates the frozen fit once on the test split.
The --activation-cache flag scores another saved activation cache (Experiment 1 pairs, Experiment 2 combinations, or the pronoun and detail-only extra runs) with the frozen fit and writes a scores CSV, optionally with paired effects.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from averagemeout import exp1_identity_axes as A, exp1_representations as R
from averagemeout.activation_cache import load_activation_cache, check_compatible
from averagemeout.exp1_axis_data import AXIS_CALIBRATION, load_axis_calibration
from averagemeout.exp1_axis_workflow import frozen_site
from averagemeout.data import OUTPUTS, file_sha256, load_config, read_csv_exact, write_env


def parser():
    """Takes:
        Nothing.
    Returns:
        argparse.ArgumentParser with the command-line options of this script.
    Purpose:
        Defines the options for the calibration inputs, output folder, test scoring and scoring of an experimental cache.
    Variables:
        ap: the argument parser being built.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--calibration", type=Path, default=AXIS_CALIBRATION,
                    help="all active rows must have approved meanings")
    ap.add_argument("--calibration-cache", type=Path, default=OUTPUTS / "activations" / "axis_calibration")
    ap.add_argument("--probe-dir", type=Path, default=OUTPUTS / "probes")
    ap.add_argument("--out", type=Path, default=OUTPUTS / "identity_axes")
    ap.add_argument("--score-test", action="store_true")
    ap.add_argument("--activation-cache", type=Path, help="score an experimental raw-state cache with a frozen fit")
    ap.add_argument("--conditions", type=Path, help="optional exact I/IA conditions for paired effects")
    ap.add_argument("--scores-out", type=Path)
    return ap


def _inputs(args, cfg):
    """Takes:
        args: parsed command-line options.
        cfg: the loaded config dictionary.
    Returns:
        Tuple (cal, states, binary, site, sources): the reviewed calibration table, its activation matrix, the binary probe, the frozen site, and a dict of source hashes.
    Purpose:
        Loads the reviewed calibration and its cache and checks that they match each other, the model and the frozen site.
    Errors:
        ValueError when the cache is not the axis-calibration cache, when its site or probe hashes differ, or when its texts differ from the reviewed calibration; it stops the run.
    Variables:
        cal: reviewed calibration statements.
        site: the frozen probe site.
        binary: the original binary probe.
        sources: hashes of the input files, used as provenance.
        index: the text table saved in the cache.
        states: the cached activation vectors.
        manifest: the cache's metadata record.
    """
    cal = load_axis_calibration(args.calibration, require_reviewed=True)
    site, binary, sources = frozen_site(cfg, args.probe_dir)
    index, states, manifest = load_activation_cache(args.calibration_cache)
    check_compatible(manifest, cfg, site)
    if manifest.get("source") != "axis_calibration":
        raise ValueError("Expected the separate axis-calibration activation cache")
    if manifest.get("site_sha256") != sources["site"] or manifest.get("binary_probe_sha256") != sources["binary_probe"]:
        raise ValueError("Axis calibration cache and frozen probe site differ")
    if index.text_id.tolist() != cal.text_id.tolist() or index.text.tolist() != cal.text.tolist():
        raise ValueError("Reviewed calibration texts differ from the extraction cache; extract them again")
    # Review/label edits alone do not require re-extraction. Exact input text and
    # model/site are checked above; record both extraction-time and current hashes.
    sources.update(axis_calibration=file_sha256(args.calibration),
        calibration_index=manifest["index_sha256"], calibration_states=manifest["states_sha256"],
        calibration_manifest=file_sha256(args.calibration_cache / "manifest.json"))
    return cal, np.asarray(states), binary, site, sources


def _evaluate(out, bundle, cal, X, part):
    """Takes:
        out: folder where the result files are written.
        bundle: the frozen fitted models and their metadata.
        cal: reviewed calibration table.
        X: activation matrix, one row per calibration text.
        part: the split to evaluate ("val" or "test").
    Returns:
        Nothing.
    Purpose:
        Evaluates the frozen fit on one split and writes its metrics, predictions, arrangement checks, coordinates and a JSON report.
    Variables:
        metrics: table of scores per model and grouping.
        predictions: table of per-text predictions.
        arrangement_metrics: scores for the specified coordinate relations.
        coordinates: per-text axis coordinates.
        report: the summary dictionary saved as JSON.
    """
    metrics, predictions = A.evaluate(bundle, cal, X, part)
    metrics.to_csv(out / f"{part}_metrics.csv", index=False)
    predictions.to_csv(out / f"{part}_predictions.csv", index=False)
    # Arrangement reports include unknown/unclear rows as ineligible, not as
    # false/low membership. They test specified coordinate relations directly.
    arrangement_metrics, coordinates = A.arrangement_report(bundle, cal, X, part)
    arrangement_metrics.to_csv(out / f"{part}_arrangement.csv", index=False)
    coordinates.to_csv(out / f"{part}_coordinates.csv", index=False)
    report = {"split": part, "status": "diagnostics; no automatic scientific validation decision",
        "frozen_file_sha256": A.load_bundle(out)["metadata"]["frozen_file_sha256"],
        "limitations": bundle["metadata"].get("limitations", []),
        "n_calibration_texts": int((cal.split == part).sum())}
    (out / f"{part}_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {part} comparison, per-axis diagnostics, and arrangement checks to {out}")


def score_cache(bundle, cache_dir, scores_out, conditions_path=None):
    """Takes:
        bundle: the frozen fitted models and their metadata.
        cache_dir: folder of the saved activation cache to score.
        scores_out: path of the scores CSV to write.
        conditions_path: optional CSV of exact I and IA conditions for paired effects; None skips them.
    Returns:
        Nothing.
    Purpose:
        Scores the cached activations with the frozen axes and writes the scores, a provenance file and, if conditions are given, paired effect tables.
    Errors:
        ValueError when the cache's model, layer, position, prompt, site or binary probe differs from the fit, or when the paired conditions fail their checks; it stops the run.
        FileExistsError when any destination file already exists; it stops the run so nothing is overwritten.
    Variables:
        index: the text table saved in the cache.
        X: the cached activation vectors.
        manifest: the cache's metadata record.
        expected_binary: hash of the binary probe used for the fit.
        scores: table of axis scores per text.
        column: an identifying column copied to the front of the scores.
        c: a candidate column name.
        effects: tuple of pair, speaker and summary effect tables, or None.
        path: the scores output path.
        destinations: every file that would be written.
        p: one destination path.
        s: a suffix name of an effect file.
        provenance: dictionary of hashes and notes saved beside the scores.
        suffix: the name of an effect table.
        frame: that effect table.
    """
    index, X, manifest = load_activation_cache(cache_dir)
    R.check_cache_compatibility(bundle, manifest)
    expected_binary = bundle["metadata"]["source_sha256"]["binary_probe"]
    if manifest.get("probe_sha256", {}).get("binary") != expected_binary:
        raise ValueError("Experimental cache used a different binary probe")
    scores = A.score_vectors(bundle, X)
    for column in reversed([c for c in ("text_id", "text", "n_tokens") if c in index]):
        scores.insert(0, column, index[column].to_numpy())
    effects = R.paired_effects(read_csv_exact(conditions_path), scores) if conditions_path else None
    path = Path(scores_out)
    destinations = [path, path.with_suffix(".provenance.json")]
    if effects is not None:
        destinations += [path.with_name(f"{path.stem}_{s}.csv") for s in ("pair_effects", "speaker_effects", "summary")]
    if any(p.exists() for p in destinations):
        raise FileExistsError("Axis scores/effects already exist; choose a new --scores-out")
    path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(path, index=False)
    provenance = {"axis_models": bundle["metadata"]["frozen_file_sha256"],
        "activation_index_sha256": manifest["index_sha256"], "activation_states_sha256": manifest["states_sha256"],
        "scores_sha256": file_sha256(path),
        "conditions_sha256": file_sha256(conditions_path) if conditions_path else None,
        "coordinate_interpretation": "Affirmation-versus-explicit-exclusion logits; not identity assignments or gender strength. Unknown meanings are not low identification.",
        "analysis_status": "Exploratory; review calibration diagnostics and text-level annotations before interpretation."}
    path.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    if effects is not None:
        for suffix, frame in zip(("pair_effects", "speaker_effects", "summary"), effects):
            frame.to_csv(path.with_name(f"{path.stem}_{suffix}.csv"), index=False)
    print(f"Saved frozen affine axis/comparison scores for {len(scores)} texts to {path}")


def main(argv=None):
    """Takes:
        argv: optional list of command-line arguments; None means use sys.argv.
    Returns:
        Nothing.
    Purpose:
        Runs one mode: score an experimental cache, evaluate the frozen fit on test, or fit and evaluate on val.
    Errors:
        ValueError when option combinations are invalid or when the calibration, site or model changed since fitting; it stops the run.
        FileNotFoundError when --score-test is used before a validation report exists; it stops the run.
        FileExistsError when test outputs or fitting outputs already exist; it stops the run so frozen results are not repeated or overwritten.
    Variables:
        args: parsed options.
        destination: where the experimental scores are written.
        cfg: the loaded config dictionary.
        cal: reviewed calibration table.
        X: calibration activation matrix.
        binary: the original binary probe.
        site: the frozen probe site.
        sources: hashes of the input files.
        bundle: the fitted or loaded models with metadata.
    """
    args = parser().parse_args(argv)
    if (args.conditions or args.scores_out) and not args.activation_cache:
        raise ValueError("--conditions/--scores-out require --activation-cache")
    if args.activation_cache and args.score_test:
        raise ValueError("Use separate commands for calibration test and experimental scoring")
    if args.activation_cache:
        destination = args.scores_out or (args.out / "scores" / args.activation_cache.parent.name / f"{args.activation_cache.name}.csv")
        score_cache(A.load_bundle(args.out), args.activation_cache, destination, args.conditions)
        return
    if args.score_test:
        if not (args.out / "val_report.json").exists():
            raise FileNotFoundError("Fit and inspect the validation diagnostics first")
        if any(args.out.glob("test_*")):
            raise FileExistsError("Test outputs already exist; frozen test evaluation is not repeated")
    elif args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Axis fitting output already exists; use a new --out for a documented revision")
    cfg = load_config(args.config)
    cal, X, binary, site, sources = _inputs(args, cfg)
    if args.score_test:
        bundle = A.load_bundle(args.out)
        if bundle["metadata"]["source_sha256"] != sources or bundle["metadata"]["model"] != cfg["model"]:
            raise ValueError("Calibration, frozen site, or model changed since fitting")
    else:
        bundle = A.fit_comparison(cal, X, binary, cfg["probes"]["C"])
        bundle["metadata"].update(schema_version=1, model=cfg["model"], layer=int(site["layer"]),
            position=site["position"], prompt="bare", source_sha256=sources,
            original_probe_validated=bool(site.get("validated", False)),
            calibration_source=str(args.calibration.resolve()), validation_status="diagnostics_only")
        A.save_bundle(args.out, bundle)
        write_env(args.out, cfg)
    _evaluate(args.out, bundle, cal, X, "test" if args.score_test else "val")


if __name__ == "__main__":
    main()

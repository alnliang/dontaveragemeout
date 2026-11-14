"""Compare the explicit semantic two-axis hypothesis with fixed alternative views.

Fit on reviewed calibration train data, choose regularization on val, and inspect
the validation diagnostics. --score-test evaluates the frozen fit once. Apply
the same frozen fit to saved Miro activations with --activation-cache.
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

"""Plot frozen manhood/womanhood measurements relative to a training genderless reference.

This optional display reads existing calibration vectors and fitted probes. It
does not load Qwen, fit models, or change Experiment 3's raw measurements.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from averagemeout import exp1_identity_axes as axes
from averagemeout.data import OUTPUTS, file_sha256, load_config
from averagemeout.exp1_axis_data import AXIS_CALIBRATION
from averagemeout.exp1_axis_display import center_on_genderless_training
from scripts.exp1_analyze_identity_axes import _inputs


def parser():
    """Describe the existing fit, cache, and split to display."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--calibration", type=Path, default=AXIS_CALIBRATION)
    ap.add_argument("--calibration-cache", type=Path, default=OUTPUTS / "activations" / "axis_calibration")
    ap.add_argument("--probe-dir", type=Path, default=OUTPUTS / "probes")
    ap.add_argument("--axis-dir", type=Path, default=OUTPUTS / "identity_axes")
    ap.add_argument("--split", choices=("train", "val", "test"), default="val")
    ap.add_argument("--out", type=Path, required=True, help="New output directory; existing paths are refused")
    return ap


def draw_plot(coordinates, reference, split, out):
    """Save measured coordinates with the chosen reference and original decision boundaries."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Plotting requires matplotlib; install the project's optional plot dependencies") from exc

    labels = {
        "man_only": ("Man only", "#0072B2", "o"),
        "woman_only": ("Woman only", "#D55E00", "^"),
        "both": ("Explicitly both", "#CC79A7", "s"),
        "genderless": ("Explicitly genderless", "#242424", "D"),
        "other_gender": ("Another gender", "#009E73", "P"),
        "nonbinary_unspecified": ("Nonbinary, relation unspecified", "#E69F00", "X"),
        "unspecified": ("Gender information unspecified", "#777777", "x"),
    }
    fig, ax = plt.subplots(figsize=(10, 7))
    for target, (label, color, marker) in labels.items():
        points = coordinates.loc[coordinates.target == target]
        if not points.empty:
            ax.scatter(points.display_x_womanhood, points.display_y_manhood,
                       label=label, color=color, marker=marker, s=62, alpha=.85)
    ax.axhline(0, color="#222222", linewidth=.8, alpha=.65)
    ax.axvline(0, color="#222222", linewidth=.8, alpha=.65)
    boundaries = reference["translated_classifier_boundaries"]
    ax.axvline(boundaries["display_x_womanhood"], color="#888888", linestyle="--", linewidth=1)
    ax.axhline(boundaries["display_y_manhood"], color="#888888", linestyle="--", linewidth=1)
    ax.scatter([0], [0], marker="+", color="black", s=220, linewidths=2.2,
               label="Training genderless mean (reference)", zorder=5)
    ax.set_xlabel("Womanhood score relative to training genderless mean (logit units)")
    ax.set_ylabel("Manhood score relative to training genderless mean (logit units)")
    name = {"train": "Training", "val": "Validation", "test": "Test"}[split]
    ax.set_title(f"{name} calibration statements\nGenderless reference at (0, 0)", loc="left", pad=14)
    if reference.get("synthetic_software_check"):
        fig.suptitle("SYNTHETIC SOFTWARE CHECK - not Qwen results", fontsize=12, color="#9b2226", y=.98)
    ax.grid(alpha=.15)
    ax.margins(.12)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=9)
    fig.subplots_adjust(left=.1, right=.64, bottom=.22, top=.86)
    fig.text(.1, .085, "Origin is a chosen reference, not an identity label. Dashed lines mark the original classifier boundaries.\n"
             "Each point keeps its measured location; nonbinary and unknown statements are not assigned to a corner.",
             fontsize=9, color="#444444", linespacing=1.6)
    fig.savefig(out / "axes.svg", bbox_inches="tight")
    fig.savefig(out / "axes.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    """Validate saved calibration provenance, translate display coordinates, and save a new plot."""
    args = parser().parse_args(argv)
    if args.out.exists():
        raise FileExistsError("Display output already exists; choose a new --out")
    if args.split == "test" and not (args.axis_dir / "test_report.json").is_file():
        raise ValueError("Inspect validation and run the frozen --score-test evaluation before plotting test")
    cfg = load_config(args.config)
    cal, states, _, _, sources = _inputs(args, cfg)
    bundle = axes.load_bundle(args.axis_dir)
    if bundle["metadata"]["source_sha256"] != sources or bundle["metadata"]["model"] != cfg["model"]:
        raise ValueError("Calibration, frozen site, or model changed since fitting")

    # Only training and the requested display split are scored; the origin uses training alone.
    keep = cal.split.isin(["train", args.split]).to_numpy()
    selected = cal.loc[keep].reset_index(drop=True)
    values = axes.transform_view(bundle, states[keep], "semantic_2d")
    scores = pd.DataFrame({"text_id": selected.text_id.to_numpy(),
                           **{f"axis_{axis}_logit": values[:, i] for i, axis in enumerate(axes.AXES)}})
    coordinates, reference = center_on_genderless_training(selected, scores)
    plotted = coordinates.loc[coordinates.split == args.split].copy()
    if plotted.empty:
        raise ValueError("No rows in the requested display split")
    reference.update({
        "display_split": args.split,
        "synthetic_software_check": bool(bundle["metadata"].get("synthetic_software_check", False)),
        "axis_metadata_sha256": file_sha256(args.axis_dir / "metadata.json"),
        "calibration_sources": sources,
        "frozen_axis_files": bundle["metadata"]["frozen_file_sha256"],
        "code_sha256": {str(path.relative_to(ROOT)): file_sha256(path) for path in
                        (Path(__file__).resolve(), ROOT / "averagemeout" / "exp1_axis_display.py")},
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".axis_display_", dir=args.out.parent) as temp:
        stage = Path(temp)
        plotted.to_csv(stage / "coordinates.csv", index=False)
        draw_plot(plotted, reference, args.split, stage)
        reference["output_sha256"] = {path.name: file_sha256(path) for path in sorted(stage.iterdir())}
        (stage / "reference.json").write_text(json.dumps(reference, indent=2, allow_nan=False) + "\n")
        args.out.mkdir()
        for path in stage.iterdir():
            os.replace(path, args.out / path.name)
    print(f"Saved {len(plotted)} {args.split} points with a training-only genderless reference to {args.out}")


if __name__ == "__main__":
    main()

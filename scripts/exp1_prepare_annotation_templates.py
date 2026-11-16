"""Create blank annotation templates for reviewers without changing source data or the approved calibration.

This is a preparation step of Experiment 1 (representation comparison: manhood and womanhood measurements fitted on calibration statements).
It reads the source pairs and the built calibration statements.
It writes identity_meanings_template.csv and calibration_targets_template.csv into data/annotations (or the chosen --out folder).
The target columns are left blank, and it refuses to run if either file already exists, so reviews are never overwritten.
"""
import argparse
from pathlib import Path

from averagemeout.exp1_axis_data import source_identity_rows
from averagemeout.data import ROOT, build_calibration, load_config, load_pairs


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing.
    Purpose:
        Writes two blank annotation templates (speaker descriptions and calibration targets) for reviewers to fill in.
    Errors:
        FileExistsError when either template already exists in the output folder; it stops the run so reviews are not overwritten.
    Variables:
        ap: the argument parser.
        args: parsed options (config path and output folder).
        names: the two template file names.
        pairs: the source pairs.
        identities: speaker descriptions with the source wording.
        calibration: the built calibration statements.
        targets: the calibration rows with an empty target column.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "annotations")
    args = ap.parse_args()
    names = ("identity_meanings_template.csv", "calibration_targets_template.csv")
    if any((args.out / name).exists() for name in names):
        raise FileExistsError("Annotation templates already exist; choose a new --out to avoid overwriting reviews")
    pairs = load_pairs()
    identities = source_identity_rows(pairs)
    calibration = build_calibration(load_config(args.config))
    targets = calibration[["text_id", "text", "class", "split", "kind", "family", "shape"]].copy()
    targets["target"] = ""
    args.out.mkdir(parents=True, exist_ok=True)
    identities.to_csv(args.out / names[0], index=False)
    targets.to_csv(args.out / names[1], index=False)
    print(f"Wrote {len(identities)} speaker descriptions and {len(targets)} calibration rows to {args.out}")
    print("New identity terms and calibration targets are blank.")
    print("Speaker descriptions preserve the source wording without axis labels or review-status fields.")


if __name__ == "__main__":
    main()

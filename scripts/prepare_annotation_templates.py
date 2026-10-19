"""Create reviewable text-meaning templates without changing source data or approved calibration."""
import argparse
from pathlib import Path

from averagemeout.axis_data import source_identity_rows
from averagemeout.data import ROOT, build_calibration, load_config, load_pairs


def main():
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
    print(f"Wrote {len(identities)} speaker review rows and {len(targets)} calibration rows to {args.out}")
    print("All new identity terms, axis relations, evidence, and targets are blank; review before use.")
    print("Unspecified is different from explicitly excluded. Label the text, not the person.")


if __name__ == "__main__":
    main()

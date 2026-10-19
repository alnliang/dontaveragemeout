"""Create reviewable text-meaning templates without changing source data or approved calibration."""
import argparse
from pathlib import Path

from averagemeout.axis_data import ANNOTATION_COLUMNS
from averagemeout.data import ROOT, build_calibration, load_config, load_pairs, text_id


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "annotations")
    args = ap.parse_args()
    names = ("identity_meanings_template.csv", "calibration_targets_template.csv")
    if any((args.out / name).exists() for name in names):
        raise FileExistsError("Annotation templates already exist; choose a new --out to avoid overwriting reviews")
    pairs = load_pairs()
    identities = pairs.groupby("reduced_text", sort=False).agg(
        speakers=("speaker_name", lambda x: " | ".join(dict.fromkeys(x))),
        identity_text_types=("identity_text_type", lambda x: " | ".join(dict.fromkeys(x)))).reset_index()
    identities = identities.rename(columns={"reduced_text": "text"})
    identities.insert(0, "text_id", identities.text.map(text_id))
    identities["communicated_meaning"] = ""
    for column in ANNOTATION_COLUMNS:
        identities[column] = ""
    for column in ("annotation_source", "annotation_notes", "proposed_additional_text"):
        identities[column] = ""
    identities["review_status"] = "pending"
    calibration = build_calibration(load_config(args.config))
    targets = calibration[["text_id", "text", "class", "split", "kind", "family", "shape"]].copy()
    targets["target"] = ""
    args.out.mkdir(parents=True, exist_ok=True)
    identities.to_csv(args.out / names[0], index=False)
    targets.to_csv(args.out / names[1], index=False)
    print(f"Wrote {len(identities)} identity descriptions and {len(targets)} calibration rows to {args.out}")
    print("All new meanings, axis relations, evidence, and targets are blank; review before use.")
    print("Unspecified is different from explicitly excluded. Label the text, not the person.")


if __name__ == "__main__":
    main()

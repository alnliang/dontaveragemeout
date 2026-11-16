"""Prepare exact reviewed single-detail inputs and controls for Experiment 3.

Example:
    python scripts/exp3_prepare_details.py --split dev --limit 2 --out outputs/exp3/dev_pilot_inputs

Selection happens before model scores exist. Omit --limit to include every
eligible single detail in the split, including details with no Experiment 2
partner. Existing output directories are never overwritten.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from averagemeout.data import (EXPANSION, RAW, SPLITS, file_sha256, load_notes, load_pairs,
                               load_silver_review, load_splits, read_csv_exact, source)
from averagemeout.exp3_inputs import build_detail_inputs


def parser():
    """Describe a reproducible, score-independent choice of narrator details."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=("dev", "heldout", "silver"), default="dev")
    ap.add_argument("--review-file", type=Path,
                    help="Gold default: data/annotations/detail_eligibility_<split>.csv")
    ap.add_argument("--limit", type=int, help="Optional positive cap in speaker/detail-ID order")
    ap.add_argument("--speaker", help="Select one exact speaker name within this split")
    ap.add_argument("--detail-id", action="append", default=[], help="Eligible detail ID; repeat to select several")
    ap.add_argument("--out", type=Path, required=True, help="New output directory (existing directories are refused)")
    return ap


def _git_revision():
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def main(argv=None):
    """Read one source partition, preserve its exact text, and save a new input set."""
    ap = parser()
    args = ap.parse_args(argv)
    out = args.out.resolve()
    if out.exists():
        ap.error("--out already exists; choose a new directory")
    for protected in (RAW, EXPANSION, ROOT / "data" / "annotations", SPLITS.parent):
        if out == protected.resolve() or protected.resolve() in out.parents:
            ap.error("--out must be outside source, split and review directories")
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be positive")
    silver = args.split == "silver"
    if silver and args.review_file:
        ap.error("Silver uses its automated eligibility file; --review-file only applies to gold")
    review_path = args.review_file or ROOT / "data" / "annotations" / f"detail_eligibility_{args.split}.csv"
    try:
        review = load_silver_review() if silver else read_csv_exact(review_path)
        result = build_detail_inputs(load_pairs(source(args.split)), load_notes(source(args.split)),
            load_splits(source(args.split)), split=args.split, review=review,
            limit=args.limit, speaker=args.speaker, detail_ids=args.detail_id)
    except (ValueError, FileNotFoundError) as exc:
        ap.error(str(exc))
    conditions, texts, details, exclusions, manifest = result
    if details.empty:
        ap.error("No eligible details selected; check the split, review decisions and selectors")
    paths = [RAW / "experimental_details.csv", RAW / "background_comparisons.csv"]
    if silver:
        paths += [EXPANSION / name for name in ("silver_miro_assembled.csv", "silver_sheet1.csv",
                    "silver_identity.csv", "silver_eligibility.csv", "silver_pairs_source.csv")]
    else:
        paths += [RAW / "miro_assembled.csv", RAW / "sheet1.csv", SPLITS, review_path]
    manifest["input_sha256"] = {str(path.resolve()): file_sha256(path) for path in paths}
    manifest["code_git_commit"] = _git_revision()
    manifest["code_sha256"] = {str(path.relative_to(ROOT)): file_sha256(path) for path in
        (Path(__file__).resolve(), ROOT / "averagemeout" / "exp3_inputs.py",
         ROOT / "averagemeout" / "experimental_inputs.py", ROOT / "averagemeout" / "exp2_composition.py",
         ROOT / "averagemeout" / "data.py")}
    manifest["review_file"] = str((EXPANSION / "silver_eligibility.csv" if silver else review_path).resolve())
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".exp3_inputs_", dir=out.parent) as temporary:
        stage = Path(temporary) / "inputs"
        stage.mkdir()
        for name, table in (("conditions", conditions), ("texts", texts),
                            ("details", details), ("exclusions", exclusions)):
            table.to_csv(stage / f"{name}.csv", index=False)
        manifest["output_sha256"] = {path.name: file_sha256(path) for path in sorted(stage.glob("*.csv"))}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        # mkdir, unlike replacing a directory, fails if another process claims this path.
        out.mkdir()
        for path in stage.iterdir():
            os.replace(path, out / path.name)
    print(f"Prepared {len(details)} details from {manifest['n_speakers']} speakers, "
          f"{len(texts)} unique texts ({args.split}) in {out}")
    if manifest["unknown_review_ids"]:
        print(f"Review IDs absent from source: {len(manifest['unknown_review_ids'])}; see manifest.json")
    if silver:
        print("Silver selections are automated and exploratory.")


if __name__ == "__main__":
    main()

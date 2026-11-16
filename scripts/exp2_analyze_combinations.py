"""Analyze Experiment 2 interaction and order effects from saved probe scores, with no model or GPU.

This script belongs to Experiment 2 (detail combination: I / A / B / AB / BA inputs and interaction and order effects).
It reads conditions.csv from the combination folder (data/derived/combinations/<split>) and scores.csv from outputs/combinations/<split>.
It writes case_effects.csv, speaker_effects.csv, summary.csv, analysis_manifest.json and report.md to outputs/combinations/<split>/analysis.
Only affine probe scores (linear readouts plus a constant, never probabilities) are used, and speakers are weighted equally in the summary.
"""
import argparse
import json
from pathlib import Path

from averagemeout.exp2_composition import analyze_combinations
from averagemeout.data import OUTPUTS, RAW, ROOT, file_sha256, read_csv_exact


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing.
    Purpose:
        Parse the command line, compute the effect tables with analyze_combinations, and write the tables, a manifest and a short report.
    Errors:
        Command-line problems (parser.error) stop the run: an output folder inside data/raw, or a non-empty output folder without --overwrite.
    Variables:
        ap: the argument parser.
        args: the parsed command-line options.
        inputs: the folder with conditions.csv.
        score_path: the path of scores.csv.
        out: the output folder.
        conditions: the saved condition texts.
        scores: the saved probe scores.
        effects: effects per case and metric.
        speaker: effects averaged per speaker.
        summary: speaker means averaged over speakers.
        name: the output table name.
        frame: the output table to save.
        n_unreviewed: the number of groups not approved by review.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="dev", choices=("dev", "heldout", "silver"))
    ap.add_argument("--input-dir", type=Path, help="default: data/derived/combinations/<split>")
    ap.add_argument("--scores", type=Path, help="default: outputs/combinations/<split>/scores.csv")
    ap.add_argument("--out", type=Path, help="default: outputs/combinations/<split>/analysis")
    ap.add_argument("--metrics", nargs="+", help="optional affine columns; otherwise all supported affine columns")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing derived output directory")
    args = ap.parse_args()
    inputs = args.input_dir or ROOT / "data" / "derived" / "combinations" / args.split
    score_path = args.scores or OUTPUTS / "combinations" / args.split / "scores.csv"
    out = args.out or OUTPUTS / "combinations" / args.split / "analysis"
    if out.resolve() == RAW.resolve() or RAW.resolve() in out.resolve().parents:
        ap.error("--out must not be inside data/raw")
    conditions = read_csv_exact(inputs / "conditions.csv")
    scores = read_csv_exact(score_path)
    effects, speaker, summary = analyze_combinations(conditions, scores, args.metrics)
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        ap.error("output directory is not empty; choose another --out or pass --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in (("case_effects", effects), ("speaker_effects", speaker), ("summary", summary)):
        frame.to_csv(out / f"{name}.csv", index=False)
    n_unreviewed = effects.loc[effects.review_status != "approved", "group_id"].nunique()
    (out / "analysis_manifest.json").write_text(json.dumps(dict(schema_version=1,
        input_sha256={str(inputs / "conditions.csv"): file_sha256(inputs / "conditions.csv"), str(score_path): file_sha256(score_path)},
        metrics=effects.metric.unique().tolist(), n_groups=int(effects.group_id.nunique()), n_unreviewed=int(n_unreviewed)), indent=2) + "\n")
    (out / "report.md").write_text(
        "# Detail-combination analysis\n\n"
        f"Analyzed {effects.group_id.nunique()} groups across {effects.speaker_name.nunique()} speakers. "
        f"{n_unreviewed} groups have not been approved through individual-detail eligibility review. "
        "Approved means both details individually passed review as preserving the baseline identity meaning; "
        "it does not mean each joint pair was separately reviewed.\n\n"
        "Interaction = score(AB) - score(A) - score(B) + score(I); BA is calculated separately. "
        "Order effect = score(AB) - score(BA). Only affine probe scores are included, never probabilities or log-probabilities.\n\n"
        "Summary values average within each speaker first, then weight speakers equally. Signed and absolute effects are both reported; "
        "absolute values are taken at the case level before averaging. Cases sharing a person or detail are dependent. "
        "No population inference or statistical significance claim is supplied.\n\n"
        "## Interpretation limits\n\n"
        "Near-zero interaction supports approximate additivity in that measurement, not literal vector averaging. "
        "The sign of a probe coordinate is a measurement convention, not a gender label for the personal detail. "
        "Order is counterbalanced, but this dataset has no matched-length or ordinary-text control. "
        "Case tables include character/word lengths for inspection; they are not length-controlled causal estimates. "
        "Interactions can reflect ordinary context and sequence processing. Check calibration/representation validation before interpreting scores.\n",
        encoding="utf-8")
    print(f"Wrote {len(effects)} case-metric rows to {out}")


if __name__ == "__main__":
    main()

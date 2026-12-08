"""Build the exact same-speaker I, A, B, AB and BA input texts from the collected Miro notes.

This script belongs to Experiment 2 (detail combination: I / A / B / AB / BA inputs and interaction and order effects).
It reads the raw pairs, notes and speaker splits (or the silver expansion files for the silver split, or data/cis for the cis split), plus an optional reviewed eligibility file.
It writes conditions.csv, texts.csv, cases.csv, exclusions.csv, eligibility_template.csv and build_manifest.json (with input file hashes) to data/derived/combinations/<split>.
Without a review file the cases are only candidates and are not approved for final claims.
"""
import argparse
import json
from pathlib import Path

from averagemeout.exp2_composition import build_combinations
from averagemeout.data import (CIS, EXPANSION, RAW, ROOT, SPLITS, file_sha256, load_notes, load_pairs, load_silver_review,
                               load_splits, read_csv_exact, source)


# Takes:
#     Nothing.
# Returns:
#     Nothing.
# Purpose:
#     Parse the command line, build the combination tables for one split and write them with a manifest to the output folder.
# Errors:
#     Command-line problems (parser.error) stop the run: --require-reviewed without --review-file, an output folder inside data/raw,
#     a review file that is the generated template, a silver run without --max-cases-per-speaker or with a review file,
#     or a non-empty output folder without --overwrite.
# Variables:
#     ap: the argument parser.
#     args: the parsed command-line options.
#     out: the output folder.
#     silver: True when the split is the silver expansion.
#     review: the review table, or None.
#     result: the six values returned by build_combinations.
#     inputs: the input files whose hashes go in the manifest.
#     f: an expansion file name.
#     p: an input file path.
#     name: the output table name.
#     frame: the output table to save.
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="dev", choices=("dev", "heldout", "silver", "cis"))
    ap.add_argument("--out", type=Path, help="default: data/derived/combinations/<split>")
    ap.add_argument("--review-file", type=Path, help="reviewed copy of eligibility_template.csv")
    ap.add_argument("--require-reviewed", action="store_true", help="only explicit include + preserves_identity_meaning=true")
    ap.add_argument("--max-cases-per-speaker", type=int, help="optional pre-response, deterministic case cap")
    ap.add_argument("--seed", type=int, default=618)
    ap.add_argument("--overwrite", action="store_true", help="replace an existing derived output directory")
    args = ap.parse_args()
    if args.require_reviewed and args.review_file is None:
        ap.error("--require-reviewed needs --review-file")
    out = args.out or ROOT / "data" / "derived" / "combinations" / args.split
    # Protect source files even when a mistaken --out is supplied.
    if out.resolve() == RAW.resolve() or RAW.resolve() in out.resolve().parents:
        ap.error("--out must not be inside data/raw")
    if args.review_file and args.review_file.resolve() == (out / "eligibility_template.csv").resolve():
        ap.error("keep your reviewed file separate from generated eligibility_template.csv")
    silver = source(args.split) == "silver"
    if silver and args.max_cases_per_speaker is None:
        ap.error("--split silver needs --max-cases-per-speaker (about 196,000 pairings are possible)")
    if silver and args.review_file:
        ap.error("--split silver uses the automated eligibility decisions of data/expansion/silver_eligibility.csv")
    review = load_silver_review() if silver else read_csv_exact(args.review_file) if args.review_file else None
    result = build_combinations(load_pairs(source(args.split)), load_notes(source(args.split)),
        load_splits(source(args.split)), split=args.split, review=review,
        require_reviewed=args.require_reviewed or silver, max_cases_per_speaker=args.max_cases_per_speaker, seed=args.seed)
    conditions, texts, cases, exclusions, template, manifest = result
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        ap.error("output directory is not empty; choose another --out or pass --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in (("conditions", conditions), ("texts", texts), ("cases", cases),
                        ("exclusions", exclusions), ("eligibility_template", template)):
        frame.to_csv(out / f"{name}.csv", index=False)
    inputs = [RAW / "miro_assembled.csv", RAW / "sheet1.csv", RAW / "experimental_details.csv", RAW / "background_comparisons.csv", SPLITS]
    if silver:  # silver reads data/expansion; the gold formula tabs only define the cluster kinds
        inputs = [EXPANSION / f for f in ("silver_miro_assembled.csv", "silver_sheet1.csv", "silver_identity.csv",
                                          "silver_eligibility.csv", "silver_pairs_source.csv")] + inputs[2:4]
    if source(args.split) == "cis":  # the cis sheet plus its kind files; the gold formula tabs define the shared kinds
        inputs = [CIS / f for f in ("identity_context_pairs.csv", "clustered_notes.csv", "cluster_kinds.csv",
                                    "identity_related_notes.csv")] + inputs[2:4]
    if args.review_file and not silver:
        inputs.append(args.review_file)
    if silver:
        manifest["review_source"] = "automated judge (scripts/auto_eligibility.py), not a human review"
    manifest["input_sha256"] = {str(p): file_sha256(p) for p in inputs}
    (out / "build_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(cases)} {manifest['selection_mode']} combinations / {len(texts)} unique texts to {out}")
    if not (args.require_reviewed or silver):
        print("Candidate data: category membership alone does not establish incidental meaning. Review eligibility_template.csv before final claims.")


if __name__ == "__main__":
    main()

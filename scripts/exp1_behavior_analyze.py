"""Exp 1 analysis: validation block, transfer table, speaker-weighted delta tables, outcomes and the case table."""
import argparse
import json

from averagemeout import exp1_behavior_analysis as A
from averagemeout.data import CLASSES, OUTPUTS, load_config, read_csv_exact, select_experimental_pairs, source

GROUPINGS = ("detail_kind", "detail_cluster", "group", "identity_text_type", "detail_text_type")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--split", default="dev", choices=("dev", "heldout", "silver"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    site = json.loads((OUTPUTS / "probes" / "site.json").read_text())
    d = OUTPUTS / "exp1" / args.split
    texts = A.numeric(read_csv_exact(d / "texts.csv"))
    pairs = read_csv_exact(d / "pairs.csv")
    n_available = len(pairs)
    pairs = select_experimental_pairs(pairs)
    if pairs.empty:
        raise ValueError("No experimental-detail pairs are available for primary Exp 1 analysis.")
    generations = [json.loads(line) for line in (d / "generations.jsonl").read_text(encoding="utf-8").splitlines()]
    # A scoped directory keeps primary results separate from older mixed-run tables.
    out = d / "analysis" / "experimental"
    out.mkdir(parents=True, exist_ok=True)

    deltas = A.pair_deltas(pairs, texts, cfg, source(args.split))
    deltas["outcome"] = [A.outcome(row, site["tau"]) for _, row in deltas.iterrows()]
    deltas.to_csv(out / "pair_deltas.csv", index=False)

    lines = ["# Exp 1 analysis", "", "## Scope", "",
             f"Primary analysis: {len(pairs)} experimental-detail pairs. "
             f"Excluded {n_available - len(pairs)} background/identity-related pairs from these run files.",
             "Background notes are reserved for later speaker-group comparisons.",
             "", "## Validation", ""]
    lines.append("All validation criteria passed." if site["validated"]
                 else "**NOT VALIDATED: the probe-based tables below are not validated measurements.**")
    lines += [f"- {k}: {v:.3f} (threshold {site['thresholds'][k]}, {'pass' if site['passed'][k] else 'FAIL'})"
              for k, v in site["metrics"].items()]
    lines += ["", f"Site: layer {site['layer']}, {site['position']}; tau ({site['tau_quantile']}): {site['tau']}", ""]

    t = texts.set_index("text_id")
    keep = ["s", *(f"p_{c}" for c in CLASSES), "argmax", "standard_broad", "aware_broad",
            *(f"{arm}_choice_{lab}" for arm in A.ARMS for lab in ("man", "woman", "outside_exclusive_man_woman", "undetermined"))]
    transfer = deltas.drop_duplicates(["speaker_name", "reduced_id"])[["speaker_name", "group", "expected_reduced", "reduced_id"]]
    transfer = transfer.join(t[keep], on="reduced_id")
    transfer.to_csv(out / "transfer.csv", index=False)

    cols = [c for c in deltas.columns if c.startswith("d_")]
    controlled = deltas[deltas["controlled"]]
    for by in GROUPINGS:
        A.speaker_weighted(controlled, [by], cols).to_csv(out / f"controlled_by_{by}.csv", index=False)
    onehot = controlled.assign(**{o: (controlled["outcome"] == o).astype(float) for o in A.OUTCOMES})
    for by in ("group", "detail_kind"):
        A.speaker_weighted(onehot, [by], list(A.OUTCOMES), absolute=False).to_csv(out / f"outcomes_by_{by}.csv", index=False)
    A.case_table(deltas, texts, generations).to_csv(out / "case_table.csv", index=False)

    lines += ["## Files", "", "- transfer.csv: reduced-text readouts per dev speaker next to expected_reduced",
              "- controlled_by_*.csv: speaker-weighted full-minus-reduced deltas, experimental-detail pairs only",
              "- outcomes_by_*.csv: speaker-weighted shares of the doc's three outcomes",
              "- case_table.csv, pair_deltas.csv"]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

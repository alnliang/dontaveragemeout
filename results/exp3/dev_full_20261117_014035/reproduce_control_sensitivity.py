#!/usr/bin/env python3
"""Reproduce descriptive Experiment 3 control sensitivity from saved CSV files.

No model inference, probe fitting, or threshold tuning is performed. For each
identity-detail case, neutral introduction N_k, and filler F_j, the comparison is

    [score(IA) - score(IF_j)] - [score(N_k A) - score(N_k F_j)].

Averaging the nine comparisons must reproduce the saved ``context_*`` effects.
The output contains case-level comparisons, equal-narrator aggregate comparisons,
and descriptive sign-stability counts. A positive/negative sign refers only to a
probe-score difference; it does not classify identity preservation or erasure.

Example, with effects.csv and scores.csv beside this script:
    python reproduce_control_sensitivity.py --out /tmp/exp3-control-check

Use --input-dir to read a different saved run. --out must be a new directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


AXES = ("manhood", "womanhood")
NEUTRALS = ("N1", "N2", "N3")
FILLERS = ("F1", "F2", "F3")


def _require_columns(frame: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = columns - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {', '.join(sorted(missing))}")


def reproduce(input_dir: Path) -> tuple[dict[str, pd.DataFrame], float]:
    """Return three derived tables after checking the saved pooled effects."""
    effects = pd.read_csv(input_dir / "effects.csv", keep_default_na=False)
    scores = pd.read_csv(input_dir / "scores.csv", keep_default_na=False)
    effect_columns = {
        "split", "speaker_name", "identity_id", "detail_id", "n_neutral",
        "n_fillers", *[f"context_{axis}" for axis in AXES],
    }
    score_columns = {
        "split", "speaker_name", "identity_id", "detail_id", "condition",
        *[f"axis_{axis}_logit" for axis in AXES],
    }
    _require_columns(effects, effect_columns, "effects.csv")
    _require_columns(scores, score_columns, "scores.csv")
    if effects.empty or scores.empty:
        raise ValueError("Input tables must be nonempty")
    if effects["split"].nunique() != 1 or set(scores["split"]) != set(effects["split"]):
        raise ValueError("Read one matching split from one completed run")
    if effects[["speaker_name", "identity_id", "detail_id"]].eq("").any().any():
        raise ValueError("Every case must have a narrator, identity ID, and detail ID")
    if effects.duplicated(["speaker_name", "detail_id"]).any():
        raise ValueError("Expected one effects row per narrator/detail ID")
    if not effects[["n_neutral", "n_fillers"]].eq(3).all().all():
        raise ValueError("This reproduction expects three neutrals and three fillers")

    keys = ["speaker_name", "identity_id", "detail_id", "condition"]
    if scores.duplicated(keys).any():
        raise ValueError("Conflicting or duplicated condition mappings in scores.csv")
    values = scores[[f"axis_{axis}_logit" for axis in AXES]].to_numpy(dtype=float)
    expected = effects[[f"context_{axis}" for axis in AXES]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.isfinite(expected).all():
        raise ValueError("Probe scores and saved context effects must be finite")
    lookup = dict(zip(scores[keys].itertuples(index=False, name=None), values))

    def get(who: str, identity: str, detail: str, condition: str) -> np.ndarray:
        key = (who, identity, detail, condition)
        if key not in lookup:
            raise ValueError(f"Missing score mapping: {key!r}")
        return lookup[key]

    # Shape: neutral introduction, filler, axis. These controls are shared.
    neutral_fillers = np.array([
        [get("", "", "", neutral + filler) for filler in FILLERS]
        for neutral in NEUTRALS
    ])
    case_grids = []
    records = []
    for row in effects.itertuples(index=False):
        ia = get(row.speaker_name, row.identity_id, row.detail_id, "IA")
        identity_fillers = np.array([
            get(row.speaker_name, row.identity_id, "", "I" + filler)
            for filler in FILLERS
        ])
        neutral_details = np.array([
            get(row.speaker_name, "", row.detail_id, neutral + "A")
            for neutral in NEUTRALS
        ])
        grid = (
            ia[None, None, :] - identity_fillers[None, :, :]
            - neutral_details[:, None, :] + neutral_fillers
        )
        case_grids.append(grid)
        for k, neutral in enumerate(NEUTRALS):
            for j, filler in enumerate(FILLERS):
                for a, axis in enumerate(AXES):
                    records.append({
                        "detail_id": row.detail_id,
                        "speaker_name": row.speaker_name,
                        "axis": axis,
                        "neutral": neutral,
                        "filler": filler,
                        "effect": float(grid[k, j, a]),
                    })

    grids = np.stack(case_grids)  # case, neutral introduction, filler, axis
    pooled = grids.mean(axis=(1, 2))
    max_error = float(np.max(np.abs(pooled - expected)))
    if not np.allclose(pooled, expected, rtol=1e-9, atol=1e-9):
        raise ValueError(
            "Nine-control means do not reproduce effects.csv; "
            f"maximum absolute error is {max_error:.12g}"
        )

    case_table = pd.DataFrame(records)
    group_keys = ["axis", "neutral", "filler"]
    narrator_means = case_table.groupby(
        [*group_keys, "speaker_name"], sort=True
    )["effect"].mean().reset_index()
    pair_means = narrator_means.groupby(group_keys, sort=True).agg(
        mean_effect=("effect", "mean"),
        n_narrators=("speaker_name", "nunique"),
    ).reset_index()
    case_counts = case_table.groupby(group_keys, sort=True).size().rename("n_cases")
    pair_means = pair_means.merge(case_counts.reset_index(), on=group_keys, validate="one_to_one")
    pair_means["aggregation"] = "within-narrator mean, then equal weight per narrator"

    n_cases = len(effects)
    n_narrators = effects["speaker_name"].nunique()
    notes = (
        f"{n_cases} identity-detail cases from {n_narrators} narrators; "
        "case counts are not counts of independent narrators. "
        "Signs use zero descriptively, not a significance test or an identity-erasure label."
    )
    pair_means["notes"] = notes
    stability_rows = []
    comparisons = (
        ("vary_filler_average_neutral", grids.mean(axis=1)),
        ("vary_neutral_average_filler", grids.mean(axis=2)),
        ("all_nine_control_pairs", grids.reshape(n_cases, 9, len(AXES))),
    )
    for comparison, contrasts in comparisons:
        for a, axis in enumerate(AXES):
            x = contrasts[:, :, a]
            low, high = x.min(axis=1), x.max(axis=1)
            negative = high < 0
            positive = low > 0
            mixed = (low < 0) & (high > 0)
            zero_only = (low == 0) & (high == 0)
            # Distinguish a zero boundary from an actual positive/negative flip.
            zero_boundary = ~(negative | positive | mixed | zero_only)
            stability_rows.append({
                "axis": axis,
                "comparison": comparison,
                "n_variants": x.shape[1],
                "n_cases": n_cases,
                "n_narrators": n_narrators,
                "all_negative": int(negative.sum()),
                "all_positive": int(positive.sum()),
                "changes_sign": int(mixed.sum()),
                "all_zero": int(zero_only.sum()),
                "zero_boundary_without_sign_flip": int(zero_boundary.sum()),
                "median_within_case_range": float(np.median(high - low)),
                "notes": notes,
            })

    return {
        "case_control_sensitivity.csv": case_table,
        "control_pair_means.csv": pair_means,
        "sign_stability.csv": pd.DataFrame(stability_rows),
    }, max_error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=Path(__file__).resolve().parent,
        help="Directory containing effects.csv and scores.csv (default: beside this script)",
    )
    parser.add_argument("--out", type=Path, required=True, help="New directory for the three derived CSV files")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out already exists; choose a new directory")
    try:
        tables, max_error = reproduce(args.input_dir)
        args.out.mkdir(parents=True, exist_ok=False)
        for filename, table in tables.items():
            table.to_csv(args.out / filename, index=False)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Saved control sensitivity to {args.out.resolve()}")
    print(f"Maximum absolute error reproducing saved pooled effects: {max_error:.12g}")
    print(tables["sign_stability.csv"][[
        "axis", "comparison", "n_cases", "n_narrators",
        "all_negative", "all_positive", "changes_sign",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()

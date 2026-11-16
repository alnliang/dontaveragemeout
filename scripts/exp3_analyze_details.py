"""Analyze saved Experiment 3 detail vectors without running or training an LLM.

Example (use paths from a completed development extraction):
    python scripts/exp3_analyze_details.py --conditions inputs/conditions.csv \
        --activation-cache outputs/activations/exp3_dev \
        --axis-dir outputs/identity_axes --out outputs/exp3/dev

The optional --token-cache contains detail-token means, not prompt-end states.
All outputs are descriptive measurements. No case is automatically called a
cancelled identity or a newly discovered semantic dimension.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from averagemeout.activation_cache import load_activation_cache  # noqa: E402
from averagemeout.data import file_sha256, read_csv_exact  # noqa: E402
from averagemeout import exp1_identity_axes as axes  # noqa: E402
from averagemeout.exp3_detail_decomposition import analyze_details  # noqa: E402


LIMITATIONS = [
    "Changes are in fixed probe measurements, not amounts of a person's gender or Qwen's generated answers.",
    "The main span uses the two semantic directions together; it does not include the old binary direction.",
    "Outside-span movement is not evidence for a new meaningful dimension or for the absence of other gender information.",
    "Filler-relative changes are comparisons with the supplied fillers, not with every possible added sentence.",
    "The same detail can change the measured identity scores and move elsewhere; outcomes are not forced into exclusive labels.",
    "Individual detail and filler rows remain available; speaker averages can conceal opposing effects.",
    "Token results, when present, describe means over detail tokens. Prompt-end probes are not applied to those states.",
    "Token context differences do not by themselves establish that the model interprets a detail's meaning differently.",
    "The fixed fit is reused without tuning here. Its validity still depends on the earlier calibration checks.",
]


def parser():
    """Describe the saved files this CPU analysis needs; no fitting or GPU flags."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--conditions", type=Path, required=True, help="Exact Experiment 3 condition CSV")
    ap.add_argument("--activation-cache", type=Path, required=True, help="Completed prompt_end cache")
    ap.add_argument("--axis-dir", type=Path, default=ROOT / "outputs" / "identity_axes")
    ap.add_argument("--token-cache", type=Path, help="Optional completed detail_mean cache")
    ap.add_argument("--allow-legacy-token-provenance", action="store_true",
                    help="Explicitly permit missing site/probe hashes in an older token cache; conflicts still fail")
    ap.add_argument("--out", type=Path, required=True, help="New output directory; existing directories are refused")
    ap.add_argument("--allow-unreviewed", action="store_true",
                    help="Explicitly allow exploratory unreviewed cases; required for silver")
    return ap


def _clean_json(value):
    """Convert array scalars and undefined ratios into portable JSON values."""
    if isinstance(value, dict):
        return {str(k): _clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean_json(v) for v in value]
    if isinstance(value, np.generic):
        return _clean_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value.resolve())
    return value


def validate_scope(conditions, allow_unreviewed=False):
    """Keep each run in one split and require an explicit choice for exploratory data."""
    if not {"split", "condition", "review_status"}.issubset(conditions):
        raise ValueError("Conditions need split, condition and review_status columns; prepare Experiment 3 inputs first")
    if conditions.empty or conditions["split"].nunique() != 1:
        raise ValueError("Analyze exactly one nonempty split per run; keep dev, heldout and silver separate")
    split = str(conditions["split"].iloc[0])
    if split not in {"dev", "heldout", "silver"}:
        raise ValueError("Conditions split must be dev, heldout or silver")
    cases = conditions.loc[conditions["condition"] == "IA"]
    if cases.empty:
        raise ValueError("No identity-plus-detail (IA) cases in conditions")
    unreviewed = cases["review_status"].ne("approved")
    if (unreviewed.any() or split == "silver") and not allow_unreviewed:
        raise ValueError("Unreviewed or silver inputs require --allow-unreviewed and will be labeled exploratory")
    return split, bool(unreviewed.any() or split == "silver")


def validate_prompt_cache(bundle, manifest):
    """Reject a changed model, measurement site or original binary-probe setup."""
    if manifest.get("position") != "prompt_end":
        raise ValueError("Main activation cache must contain prompt_end states")
    axes.check_cache_compatibility(bundle, manifest)
    expected = bundle["metadata"].get("source_sha256", {}).get("binary_probe")
    if not expected:
        raise ValueError("Frozen axis metadata is missing the source binary-probe hash")
    if manifest.get("probe_sha256", {}).get("binary") != expected:
        raise ValueError("Activation cache used a different binary probe from the frozen axis fit")


def validate_token_cache(prompt_index, prompt_manifest, token_index, token_manifest, *, allow_legacy=False):
    """Check matching extraction setup while allowing the intended token-position change."""
    if token_manifest.get("position") != "detail_mean":
        raise ValueError("Token cache must contain detail_mean states, not prompt_end states")
    for key in ("model", "layer", "prompt", "calibration_sha256", "hidden_size"):
        if token_manifest.get(key) != prompt_manifest.get(key):
            raise ValueError(f"Detail-token cache differs from prompt-end cache: {key}")
    missing = []
    for key in ("site_sha256", "probe_sha256"):
        if key not in token_manifest:
            if not allow_legacy:
                raise ValueError(f"Legacy token cache lacks {key}; use --allow-legacy-token-provenance only after checking its source")
            missing.append(key)
        elif token_manifest[key] != prompt_manifest.get(key):
            raise ValueError(f"Detail-token cache differs from prompt-end cache: {key}")
    left = prompt_index.set_index("text_id")["text"].to_dict()
    right = token_index.set_index("text_id")["text"].to_dict()
    if left != right:
        raise ValueError("Detail-token cache must contain the same exact texts as the prompt-end cache")
    return missing


def _display(value):
    """Make CSV strings safe to read inside a Markdown table."""
    if pd.isna(value):
        return "not defined"
    if isinstance(value, (float, np.floating)):
        return f"{value:.6g}"
    return str(value).replace("|", "\\|").replace("\r\n", " / ").replace("\n", " / ")


def _markdown_table(frame, columns):
    return ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"] + [
        "| " + " | ".join(_display(row[col]) for col in columns) + " |" for _, row in frame.iterrows()
    ]


def make_report(results, split, exploratory, token_present, synthetic=False, legacy_token_fields=()):
    """Show one traceable case and describe what each output does and does not measure."""
    effects, scores = results["effects"], results["scores"]
    if effects.empty:
        raise ValueError("No complete detail cases were analyzed")
    first = effects.iloc[0]
    scope = "exploratory (includes unreviewed inputs or machine-selected silver)" if exploratory else "reviewed inputs"
    lines = ["# Experiment 3: detail decomposition", ""]
    if synthetic:
        lines.extend(["**SYNTHETIC SOFTWARE CHECK — these are invented vectors, not research findings.**", ""])
    if legacy_token_fields:
        lines.extend(["**Legacy token-cache provenance explicitly allowed:** missing " +
                      ", ".join(legacy_token_fields) + ". Other extraction fields and exact texts matched, but these hashes could not be verified.", ""])
    lines.extend([
        f"Split: **{split}**. Scope: **{scope}**.", "",
        f"Analyzed {len(effects)} identity–detail cases from {effects['speaker_name'].nunique()} speakers.",
        "Each case is kept in effects.csv; speaker means are computed before the equal-speaker summary.", "",
        "## First case", "", f"Speaker: {_display(first['speaker_name'])}", "",
        f"Identity text: {_display(first['identity_text'])}", "",
        f"Detail text: {_display(first['detail_text'])}", "",
    ])
    # Shared N/F controls have blank IDs; retain those alongside this case's inputs.
    keep = ((scores["speaker_name"].eq(first["speaker_name"]) | scores["speaker_name"].eq("")) &
            (scores["identity_id"].eq(first["identity_id"]) | scores["identity_id"].eq("")) &
            (scores["detail_id"].eq(first["detail_id"]) | scores["detail_id"].eq("")))
    selected = scores.loc[keep].drop_duplicates(["condition", "text_id"])
    lines.extend(_markdown_table(selected, ["condition", "text", "axis_manhood_logit", "axis_womanhood_logit"]))
    lines.extend(["", "The following are raw probe-score differences, not probabilities or amounts of gender.", ""])
    rows = []
    for axis in ("manhood", "womanhood"):
        rows.append({"measurement": axis, "detail change": first[f"delta_{axis}"],
                     "mean filler change": first[f"filler_delta_{axis}"],
                     "detail minus fillers": first[f"corrected_{axis}"],
                     "neutral detail minus fillers": first[f"neutral_corrected_{axis}"],
                     "difference between contexts": first[f"context_{axis}"]})
    frame = pd.DataFrame(rows)
    lines.extend(_markdown_table(frame, list(frame.columns)))
    lines.extend(["", "## How the comparisons are calculated", "",
        "- Detail change: score(IA) − score(I).",
        "- Mean filler change: average over fillers of score(IF) − score(I).",
        "- Detail minus fillers: score(IA) − average score(IF).",
        "- Neutral detail minus fillers: average score(NA) − average score(NF).",
        "- Difference between contexts: the identity detail-minus-fillers change minus the neutral one.",
        "- Vector movement is split jointly along the two semantic directions and outside them. The squared-length share is undefined for an exactly zero change.",
        "", "## Output files", "",
        "- scores.csv: exact input texts, controls and their two end-of-prompt probe scores.",
        "- effects.csv: every individual identity–detail comparison, including controls and vector movement.",
        "- speakers.csv: averages within each speaker.",
        "- summary.csv: averages of speaker means, with equal weight per speaker.",
        "- provenance.json: input hashes, fitted-measurement hashes, extraction setup and code revision.", "",
        "Detail-token comparisons were included." if token_present else
        "Detail-token comparisons were not run: no --token-cache was supplied. End-of-prompt results are still complete.",
        "", "## Interpretation limits", "", *[f"- {item}" for item in LIMITATIONS], "",
    ])
    return "\n".join(lines)


def _git_record():
    """Record the current checkout without requiring a git executable or a commit."""
    record = {"commit": None, "dirty": None}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    except OSError:
        return record
    if commit.returncode == 0:
        record["commit"] = commit.stdout.strip()
    if status.returncode == 0:
        record["dirty"] = bool(status.stdout.strip())
    return record


def run(args):
    """Load fixed measurements and caches, validate them, then publish a new output folder."""
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"Output directory already exists: {out}; choose a new --out")
    conditions = read_csv_exact(args.conditions)
    split, exploratory = validate_scope(conditions, args.allow_unreviewed)
    bundle = axes.load_bundle(args.axis_dir)
    index, states, manifest = load_activation_cache(args.activation_cache)
    validate_prompt_cache(bundle, manifest)
    if manifest.get("split") not in (None, split):
        raise ValueError("Activation-cache split does not match the conditions")
    recorded_conditions = manifest.get("conditions_sha256")
    if recorded_conditions and recorded_conditions != file_sha256(args.conditions):
        raise ValueError("Conditions changed since the activation cache was extracted")
    token_index = token_states = token_manifest = None
    legacy_token_fields = []
    if args.allow_legacy_token_provenance and args.token_cache is None:
        raise ValueError("--allow-legacy-token-provenance requires --token-cache")
    if args.token_cache is not None:
        token_index, token_states, token_manifest = load_activation_cache(args.token_cache)
        legacy_token_fields = validate_token_cache(index, manifest, token_index, token_manifest,
                                                   allow_legacy=args.allow_legacy_token_provenance)
    results = analyze_details(conditions, index, states, bundle,
                              token_index=token_index, token_states=token_states)
    if set(results) != {"scores", "effects", "speakers", "summary"}:
        raise ValueError("Unexpected detail-analysis output tables")
    synthetic = bool(manifest.get("synthetic", False) or bundle["metadata"].get("synthetic", False)
                     or (token_manifest or {}).get("synthetic", False))
    provenance = {
        "schema_version": 1, "experiment": "detail_decomposition", "split": split,
        "exploratory": exploratory, "synthetic": synthetic,
        "allow_unreviewed": bool(args.allow_unreviewed),
        "allow_legacy_token_provenance": bool(args.allow_legacy_token_provenance),
        "unverified_legacy_token_fields": legacy_token_fields,
        "conditions": {"path": Path(args.conditions).resolve(), "sha256": file_sha256(args.conditions)},
        "axis_dir": Path(args.axis_dir).resolve(),
        "axis_metadata_sha256": file_sha256(Path(args.axis_dir) / "metadata.json"),
        "frozen_axis_files": bundle["metadata"]["frozen_file_sha256"],
        "activation_cache": {"path": Path(args.activation_cache).resolve(), "manifest": manifest,
                             "manifest_sha256": file_sha256(Path(args.activation_cache) / "manifest.json")},
        "token_cache": None if token_manifest is None else {
            "path": Path(args.token_cache).resolve(), "manifest": token_manifest,
            "manifest_sha256": file_sha256(Path(args.token_cache) / "manifest.json")},
        "span": "joint raw-space manhood and womanhood directions only",
        "git": _git_record(),
        "code_sha256": {str(p.relative_to(ROOT)): file_sha256(p) for p in (
            Path(__file__).resolve(), ROOT / "averagemeout" / "exp3_detail_decomposition.py")},
        "python": sys.version,
        "packages": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scikit-learn")},
        "row_counts": {name: len(frame) for name, frame in results.items()},
        "limitations": LIMITATIONS,
    }
    report = make_report(results, split, exploratory, token_manifest is not None, synthetic, legacy_token_fields)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{out.name}-", dir=out.parent))
    try:
        for name, frame in results.items():
            frame.to_csv(temporary / f"{name}.csv", index=False)
        (temporary / "report.md").write_text(report, encoding="utf-8")
        provenance["output_sha256"] = {p.name: file_sha256(p) for p in sorted(temporary.iterdir())}
        (temporary / "provenance.json").write_text(
            json.dumps(_clean_json(provenance), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        if out.exists():
            raise FileExistsError(f"Output directory appeared during analysis: {out}")
        os.rename(temporary, out)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    print(f"Saved {len(results['effects'])} detail cases ({split}) to {out}")
    return results


if __name__ == "__main__":
    run(parser().parse_args())

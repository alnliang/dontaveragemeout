"""Do details cancel the gender representation, or add something separate? (CPU; needs the combination cache,
the detail-only cache and the frozen gold-only axes.)

Writes outputs/decomposition/<split>/{case_effects,speaker_effects,summary}.csv. Speakers are averaged first; the
summary is the mean over speakers with a 95% speaker bootstrap interval. Definitions: averagemeout/decomposition.py.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from averagemeout.activation_cache import load_activation_cache
from averagemeout.collection_eval import bootstrap_ci
from averagemeout.data import OUTPUTS, ROOT
from averagemeout.decomposition import axis_coords, detail_effects, gender_basis, predicted_targets
from averagemeout.identity_axes import load_bundle
from averagemeout.representations import check_cache_compatibility

CHUNK = 600  # cases per chunk (keeps the 3 x d detail states in memory small); even, so partners stay together


def build_rows(cases, cond):
    """One row per (case, side): ids of I, I+detail, detail, and the other detail of the same case."""
    t = cond.set_index(["group_id", "condition"])["text_id"]
    rows = []
    for c in cases.to_dict("records"):
        for side, label in (("a", "A"), ("b", "B")):
            rows.append({"group_id": c["group_id"], "speaker_name": c["speaker_name"], "side": side,
                         "detail_id": c[f"{side}_detail_id"], "I": t[(c["group_id"], "I")],
                         "IA": t[(c["group_id"], label)]})
    return pd.DataFrame(rows)


def run(split, axis_dir, out):
    bundle = load_bundle(axis_dir)
    basis = gender_basis(bundle)
    coords = lambda X: axis_coords(bundle, np.asarray(X, dtype=float))
    targets = {v: (lambda X, v=v: predicted_targets(bundle, np.asarray(X, dtype=float), v)) for v in ("semantic_2d", "full")}
    cases = pd.read_csv(ROOT / "data" / "derived" / "combinations" / split / "cases.csv", dtype=str, keep_default_na=False)
    cond = pd.read_csv(OUTPUTS / "combinations" / split / "conditions.csv", dtype=str, keep_default_na=False)
    dcond = pd.read_csv(OUTPUTS / "experiments" / f"detailonly_{split}" / "conditions.csv", dtype=str, keep_default_na=False)
    ci, cs, cm = load_activation_cache(OUTPUTS / "activations" / "combinations" / split)
    di, ds, dm = load_activation_cache(OUTPUTS / "activations" / "experiments" / f"detailonly_{split}")
    for m in (cm, dm):
        check_cache_compatibility(bundle, m)
        if m.get("probe_sha256", {}).get("binary") != bundle["metadata"]["source_sha256"]["binary_probe"]:
            raise ValueError("Cache used a different binary probe than the frozen bundle")
    cpos = {t: i for i, t in enumerate(ci.text_id)}
    dpos = {t: i for i, t in enumerate(di.text_id)}
    dt = dcond.set_index(["detail_id", "condition"])["text_id"]
    nt = dcond[dcond.condition.isin(["N1", "N2", "N3"])].set_index("condition")["text_id"]
    h_N = np.stack([ds[dpos[nt[f"N{k}"]]] for k in (1, 2, 3)]).astype(float)
    rows = build_rows(cases, cond)
    parts = []
    for s in range(0, len(rows), 2 * CHUNK):
        r = rows.iloc[s:s + 2 * CHUNK].reset_index(drop=True)
        g = lambda ids: np.stack([cs[cpos[t]] for t in ids]).astype(float)
        h_NA = np.stack([[ds[dpos[dt[(d, f"N{k}A")]]] for k in (1, 2, 3)] for d in r.detail_id]).astype(float)
        h_A0 = np.stack([ds[dpos[dt[(d, "A0")]]] for d in r.detail_id]).astype(float)
        eff = detail_effects(g(r.I), g(r.IA), h_A0, h_NA, h_N, basis, coords, targets,
                             partner=np.arange(len(r)) ^ 1)
        parts.append(pd.concat([r[["group_id", "speaker_name", "side", "detail_id"]], pd.DataFrame(eff)], axis=1))
        print(f"{split}: {min(s + 2 * CHUNK, len(rows))}/{len(rows)} rows", flush=True)
    case = pd.concat(parts, ignore_index=True)
    measures = [c for c in case.columns if c not in ("group_id", "speaker_name", "side", "detail_id")]
    speaker = case.groupby("speaker_name")[measures].mean().reset_index()
    summary = []
    for m in measures:
        v = speaker[m].dropna().to_numpy()
        if len(v):
            mean, lo, hi = bootstrap_ci(v)
            summary.append({"split": split, "measure": m, "n_speakers": len(v), "mean": mean, "ci_low": lo, "ci_high": hi})
    out.mkdir(parents=True, exist_ok=True)
    case.to_csv(out / "case_effects.csv", index=False)
    speaker.to_csv(out / "speaker_effects.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", required=True, choices=("dev", "heldout", "silver"))
    ap.add_argument("--axis-dir", type=Path, default=OUTPUTS / "identity_axes")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    run(a.split, a.axis_dir, a.out or OUTPUTS / "decomposition" / a.split)

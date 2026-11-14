"""Compare gold dev, gold held-out and silver per identity group (CPU only).

Every set is reported separately, plus a joint table (set "pooled_gold_silver", Alan 2026-11-13) in which dev, held-out and
silver speakers form one dataset; a speaker present in two sets counts once per set. Axes are fitted on gold only.

Reads per-speaker effects of Experiment 1 (axis scores of I vs I+detail) and Experiment 2 (detail combinations).
For each set x identity group x measure: n speakers, mean, 95% speaker bootstrap interval. Silver is also
reweighted to the gold group mix (stratified bootstrap within group), so group composition is not the difference.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from averagemeout.collection_eval import bootstrap_ci
from averagemeout.data import OUTPUTS, load_splits, source

EXP2_EFFECTS = ("delta_a", "delta_b", "interaction_ab", "interaction_ba", "order_ab_minus_ba",
                "abs_interaction_ab", "abs_order_ab_minus_ba")


def exp1_long(speaker):
    """Per-speaker Experiment 1 table -> speaker, measure, value."""
    out = []
    for col in ("mean_delta", "mean_abs_delta"):
        out.append(pd.DataFrame({"speaker_name": speaker["speaker_name"],
                                 "measure": "exp1:" + speaker["measurement"] + ":" + col, "value": speaker[col]}))
    return pd.concat(out, ignore_index=True)


def exp2_long(speaker):
    out = []
    for col in EXP2_EFFECTS:
        if col in speaker:
            out.append(pd.DataFrame({"speaker_name": speaker["speaker_name"],
                                     "measure": "exp2:" + speaker["metric"] + ":" + col, "value": speaker[col]}))
    return pd.concat(out, ignore_index=True)


def exp3_long(speaker):
    """Detail decomposition (scripts/analyze_cancel_vs_dimension.py): one measure per column."""
    cols = [c for c in speaker.columns if c != "speaker_name"]
    return pd.concat([pd.DataFrame({"speaker_name": speaker["speaker_name"], "measure": "exp3:" + c,
                                    "value": speaker[c]}).dropna() for c in cols], ignore_index=True)


def group_table(long, groups, set_name):
    """set x group x measure: n speakers, mean, 95% speaker bootstrap interval."""
    df = long.merge(groups, on="speaker_name", validate="many_to_one")
    rows = []
    for (g, m), part in df.groupby(["group", "measure"], sort=True):
        mean, lo, hi = bootstrap_ci(part["value"].to_numpy())
        rows.append(dict(set=set_name, group=g, measure=m, n_speakers=len(part), mean=mean, ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)


def reweighted(long, groups, gold_mix, set_name, n=10_000, seed=618, level=0.95):
    """Mean with gold group weights (renormalised over groups present); bootstrap resamples speakers within group."""
    df = long.merge(groups, on="speaker_name", validate="many_to_one")
    rng = np.random.default_rng(seed)
    rows = []
    for m, part in df.groupby("measure", sort=True):
        cells = {g: p["value"].to_numpy(float) for g, p in part.groupby("group") if g in gold_mix}
        if not cells:
            continue
        w = np.array([gold_mix[g] for g in cells], float)
        w /= w.sum()
        point = float(sum(wi * v.mean() for wi, v in zip(w, cells.values())))
        boot = sum(wi * rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1) for wi, v in zip(w, cells.values()))
        lo, hi = np.quantile(boot, [(1 - level) / 2, (1 + level) / 2])
        rows.append(dict(set=set_name + "_reweighted_to_gold", measure=m, n_speakers=sum(len(v) for v in cells.values()),
                         mean=point, ci_low=float(lo), ci_high=float(hi),
                         groups=";".join(f"{g}:{wi:.3f}" for g, wi in zip(cells, w))))
    return pd.DataFrame(rows)


def pooled(longs, groups_by_set, name="pooled_gold_silver"):
    """One dataset from several sets: speakers keyed by set:name so nobody is merged or dropped."""
    long = pd.concat([l.assign(speaker_name=s + ":" + l["speaker_name"]) for s, l in longs.items()], ignore_index=True)
    groups = pd.concat([g.assign(speaker_name=s + ":" + g["speaker_name"]) for s, g in groups_by_set.items()],
                       ignore_index=True)
    return group_table(long, groups, name)


def load_set(split):
    exp1 = OUTPUTS / "identity_axes" / f"pairs_{split}_speaker_effects.csv"
    exp2 = OUTPUTS / "combinations" / split / "analysis_axes" / "speaker_effects.csv"
    parts = []
    if exp1.exists():
        parts.append(exp1_long(pd.read_csv(exp1)))
    if exp2.exists():
        parts.append(exp2_long(pd.read_csv(exp2)))
    exp3 = OUTPUTS / "decomposition" / split / "speaker_effects.csv"
    if exp3.exists():
        parts.append(exp3_long(pd.read_csv(exp3)))
    return pd.concat(parts, ignore_index=True) if parts else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sets", nargs="+", default=["dev", "heldout", "silver"], choices=("dev", "heldout", "silver"))
    ap.add_argument("--out", type=Path, default=OUTPUTS / "compare_sets")
    args = ap.parse_args()
    tables, longs, groups_by_set = [], {}, {}
    for split in args.sets:
        long = load_set(split)
        if long is None:
            print(f"skip {split}: no speaker-effects files yet")
            continue
        longs[split] = long
        groups = load_splits(source(split))[["speaker_name", "group"]]
        groups_by_set[split] = groups
        tables.append(group_table(long, groups, split))
    if len(longs) > 1:
        tables.append(pooled(longs, groups_by_set))
    if not tables:
        raise SystemExit("no sets with effects files")
    result = pd.concat(tables, ignore_index=True)
    gold = [s for s in longs if s != "silver"]
    if "silver" in longs and gold:
        gold_groups = load_splits("gold")[["speaker_name", "group"]]
        used = set().union(*(set(longs[s]["speaker_name"]) for s in gold))
        mix = gold_groups[gold_groups["speaker_name"].isin(used)]["group"]
        gold_mix = mix.value_counts().to_dict()
        silver_groups = load_splits("silver")[["speaker_name", "group"]]
        result = pd.concat([result, reweighted(longs["silver"], silver_groups, gold_mix, "silver")], ignore_index=True)
    args.out.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out / "by_group.csv", index=False)
    print(f"Wrote {len(result)} rows for sets {list(longs)} to {args.out / 'by_group.csv'}")


if __name__ == "__main__":
    main()

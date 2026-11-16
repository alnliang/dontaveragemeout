"""Compare gold dev, gold held-out and silver per identity group (CPU only).

This is a shared step after Experiments 1 and 2. It reads the per-speaker effects of Experiment 1 (the change in the manhood and womanhood measurements, called axes, between I and I plus a detail) and of Experiment 2 (detail combinations). For each set, identity group and measure it writes the number of speakers, the mean and a 95% bootstrap interval (resampling speakers) to outputs/compare_sets/by_group.csv. It also adds a pooled table of all sets, with a speaker in two sets counted once per set, and a silver table reweighted to the gold group mix. The axes are fitted on gold data only.

Names:
    EXP2_EFFECTS: the Experiment 2 effect columns that are compared.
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
    """Takes:
        speaker: DataFrame of per-speaker Experiment 1 effects.
    Returns:
        DataFrame with columns speaker_name, measure, value.
    Purpose:
        Turns the wide Experiment 1 table into one row per speaker and measure.
    Variables:
        out: tables built so far.
        col: the effect column being turned into rows.
    """
    out = []
    for col in ("mean_delta", "mean_abs_delta"):
        out.append(pd.DataFrame({"speaker_name": speaker["speaker_name"],
                                 "measure": "exp1:" + speaker["measurement"] + ":" + col, "value": speaker[col]}))
    return pd.concat(out, ignore_index=True)


def exp2_long(speaker):
    """Takes:
        speaker: DataFrame of per-speaker Experiment 2 effects.
    Returns:
        DataFrame with columns speaker_name, measure, value.
    Purpose:
        Turns the Experiment 2 effect columns that exist into one row per speaker and measure.
    Variables:
        out: tables built so far.
        col: the effect column being turned into rows.
    """
    out = []
    for col in EXP2_EFFECTS:
        if col in speaker:
            out.append(pd.DataFrame({"speaker_name": speaker["speaker_name"],
                                     "measure": "exp2:" + speaker["metric"] + ":" + col, "value": speaker[col]}))
    return pd.concat(out, ignore_index=True)


def group_table(long, groups, set_name):
    """Takes:
        long: DataFrame of speaker_name, measure, value.
        groups: DataFrame mapping speaker_name to group.
        set_name: str, the set label.
    Returns:
        DataFrame with set, group, measure, n_speakers, mean, ci_low and ci_high.
    Purpose:
        Summarises each identity group and measure with a mean and a 95% speaker bootstrap interval.
    Variables:
        df: values joined with groups.
        rows: output rows.
        g: group name.
        m: measure name.
        part: rows of one group and measure.
        mean: mean value.
        lo: interval low end.
        hi: interval high end.
    """
    df = long.merge(groups, on="speaker_name", validate="many_to_one")
    rows = []
    for (g, m), part in df.groupby(["group", "measure"], sort=True):
        mean, lo, hi = bootstrap_ci(part["value"].to_numpy())
        rows.append(dict(set=set_name, group=g, measure=m, n_speakers=len(part), mean=mean, ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)


def reweighted(long, groups, gold_mix, set_name, n=10_000, seed=618, level=0.95):
    """Takes:
        long: DataFrame of speaker_name, measure, value.
        groups: DataFrame mapping speaker_name to group.
        gold_mix: dict, number of gold speakers per group.
        set_name: str, the set label.
        n: int, number of bootstrap resamples.
        seed: int, random seed.
        level: float, interval level.
    Returns:
        DataFrame with the reweighted mean and interval per measure.
    Purpose:
        Computes the mean using the gold group weights (renormalised over groups present) and bootstraps speakers within each group.
    Variables:
        df: values joined with groups.
        rng: random generator.
        rows: output rows.
        m: measure name.
        part: rows of one measure.
        cells: values per group.
        g: group name.
        p: rows of one group.
        w: group weights.
        wi: one weight.
        v: values of one group.
        point: weighted mean.
        boot: bootstrap means.
        lo: interval low end.
        hi: interval high end.
    """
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
    """Takes:
        longs: dict, set name to long table.
        groups_by_set: dict, set name to group table.
        name: str, label of the pooled set.
    Returns:
        DataFrame like group_table, for all sets together.
    Purpose:
        Builds one dataset from several sets, prefixing speaker names with the set so nobody is merged or dropped.
    Variables:
        l: the long table of one set.
        s: set name.
        g: the group table of one set.
        long: all long tables joined.
        groups: all group tables joined.
    """
    long = pd.concat([l.assign(speaker_name=s + ":" + l["speaker_name"]) for s, l in longs.items()], ignore_index=True)
    groups = pd.concat([g.assign(speaker_name=s + ":" + g["speaker_name"]) for s, g in groups_by_set.items()],
                       ignore_index=True)
    return group_table(long, groups, name)


def load_set(split):
    """Takes:
        split: str, one of dev, heldout or silver.
    Returns:
        DataFrame in long form, or None when no effects files exist.
    Purpose:
        Loads the Experiment 1 and Experiment 2 speaker effects of one set.
    Variables:
        exp1: path of the Experiment 1 effects file.
        exp2: path of the Experiment 2 effects file.
        parts: tables found.
    """
    exp1 = OUTPUTS / "identity_axes" / f"pairs_{split}_speaker_effects.csv"
    exp2 = OUTPUTS / "combinations" / split / "analysis_axes" / "speaker_effects.csv"
    parts = []
    if exp1.exists():
        parts.append(exp1_long(pd.read_csv(exp1)))
    if exp2.exists():
        parts.append(exp2_long(pd.read_csv(exp2)))
    return pd.concat(parts, ignore_index=True) if parts else None


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing.
    Purpose:
        Builds the per-group, pooled and reweighted tables and writes by_group.csv.
    Errors:
        SystemExit when no set has effects files; stops the run. A set without files is skipped with a message.
    Variables:
        ap: the argument parser.
        args: the parsed arguments.
        tables: result tables.
        longs: long table per set.
        groups_by_set: group table per set.
        split: set name.
        long: long table of one set.
        groups: group table of one set.
        result: all tables joined.
        gold: names of the gold sets present.
        s: set name.
        gold_groups: gold group table.
        used: gold speakers with effects.
        mix: groups of those speakers.
        gold_mix: speakers per gold group.
        silver_groups: silver group table.
    """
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

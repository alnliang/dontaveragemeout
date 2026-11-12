"""Score pipelines' picks against the hand-picked notes (docs/data_expansion.md, section 5) for dev or test narrators.

Reads outputs/collection/picks/<pipeline>_<model>.csv and, when present, judge decisions in
outputs/collection/judged.csv with each run's candidate pairs in judge_candidates.csv (judge_collection.py run).
For runs a person fully checked (data/expansion/fallback_check_N.csv, judge_collection.py fallback), the person's
labels replace the judge's answers on the pairs it accepted. Writes outputs/collection_eval/<split>/:
summary.csv (one row per run, with cluster agreement), per_narrator.csv, by_group.csv (recall per identity group),
comparisons.csv (the top run against each other run: paired sign-flip tests, Holm-corrected) and clusters/<run>.json.
On the test split it ends by flagging the top run and any run within 5 points of it that a person hasn't fully checked.
"""
import argparse
import json
import re

import numpy as np
import pandas as pd

from averagemeout import collection as C
from averagemeout import collection_eval as E
from averagemeout.data import OUTPUTS, ROOT, read_csv_exact

PICKS, OUT = OUTPUTS / "collection" / "picks", OUTPUTS / "collection_eval"
CHECKS = ROOT / "data" / "expansion"


def judge_answers(folder=OUTPUTS / "collection"):
    """{(narrator, start, end, sheet_row): the judge's same-fact answer}."""
    j = pd.read_csv(folder / "judged.csv")
    return {t: str(f).lower() in ("true", "yes", "1")
            for t, f in zip(zip(j["narrator"], j["start"], j["end"], j["sheet_row"]), j["same_fact"])}


def person_labels(checks=CHECKS):
    """{pair: same fact?} from the labeled rows of every person check of the judge (fallback_check_N.csv)."""
    out = {}
    for path in sorted(checks.glob("fallback_check_*.csv")):
        if not re.fullmatch(r"fallback_check_\d+\.csv", path.name):
            continue  # card sheets and other copies are not label files
        df = pd.read_csv(path, dtype={"same_fact": str}, keep_default_na=False)
        df = df[df["same_fact"].str.strip().str.lower().isin(["y", "n", "yes", "no"])]
        out |= {(n, int(s), int(e), int(r)): f.strip().lower().startswith("y")
                for n, s, e, r, f in zip(df["narrator"], df["start"], df["end"], df["sheet_row"], df["same_fact"])}
    return out


def _runs(folder, narrators):
    """{(run, sample): that run's own candidate pairs}, limited to `narrators` when given."""
    c = pd.read_csv(folder / "judge_candidates.csv")
    if narrators is not None:
        c = c[c["narrator"].isin(narrators)]
    return {(run, int(sample)): set(zip(part["narrator"], part["start"], part["end"], part["sheet_row"]))
            for (run, sample), part in c.groupby(["run", "sample"])}


def judged(folder=OUTPUTS / "collection", checks=CHECKS, narrators=None):
    """{(run, sample): the same-fact pairs among that run's own candidates}, so a run's semantic score never depends on
    which other runs were judged. For a run whose every judge-accepted pair a person checked (section 8's fallback),
    the person's labels decide those pairs; every other run keeps the judge's answers. Labels on pairs the judge
    rejected (the decoys) never change a score: they only measure how often the judge misses a match."""
    if not (folder / "judged.csv").exists() or not (folder / "judge_candidates.csv").exists():
        return {}
    judge, person = judge_answers(folder), person_labels(checks)
    out = {}
    for key, own in _runs(folder, narrators).items():
        accepted = {t for t in own if judge.get(t)}
        full = bool(accepted) and all(t in person for t in accepted)
        out[key] = frozenset(t for t in accepted if person[t]) if full else frozenset(accepted)
    return out


def person_checked(folder=OUTPUTS / "collection", checks=CHECKS, narrators=None):
    """{(run, sample): (pairs the judge accepted among the run's own candidates, how many of them a person labeled)}.
    A run whose two counts are equal is scored from people's labels."""
    if not (folder / "judged.csv").exists() or not (folder / "judge_candidates.csv").exists():
        return {}
    judge, person = judge_answers(folder), person_labels(checks)
    return {key: (len(acc := {t for t in own if judge.get(t)}), sum(t in person for t in acc))
            for key, own in _runs(folder, narrators).items()}


def judge_vs_person(folder=OUTPUTS / "collection", checks=CHECKS, narrators=None):
    """How the judge's answers compare with people's labels on the pairs a person checked."""
    if not (folder / "judged.csv").exists():
        return {}
    judge, person = judge_answers(folder), person_labels(checks)
    person = {t: v for t, v in person.items() if narrators is None or t[0] in narrators}
    acc = [same for t, same in person.items() if judge.get(t) is True]
    rej = [same for t, same in person.items() if judge.get(t) is False]
    return dict(accepted_checked=len(acc), accepted_confirmed=int(sum(acc)),
                rejected_checked=len(rej), rejected_but_same_fact=int(sum(rej)))


def clusters(picks, gold, judged=frozenset()):
    """Cluster agreement (metric 3) on the hand-picked notes a run found: each matched note's team cluster against the
    cluster of the highest-scored capped pick that matched it. Notes the run missed are not counted."""
    top = E.capped(picks, gold, 3)
    best = {}
    for i, row in E.matches(top, gold, judged)["semantic"]:
        if row not in best or top.at[i, "score"] > top.at[best[row], "score"]:
            best[row] = i
    if not best:
        return None
    true = gold.set_index("sheet_row").loc[list(best), "cluster"].tolist()
    return dict(matched_notes=len(best),
                **E.cluster_agreement(true, top.loc[list(best.values()), "cluster"].tolist(), list(C.CLUSTERS)))


def by_group(first):
    """Mean per-narrator recall of each run's first sample (cap 3x) within each identity group of the manifest."""
    groups = read_csv_exact(ROOT / "data" / "transcripts" / "manifest.csv").set_index("narrator")["group"]
    df = first.assign(group=first["narrator"].map(groups))
    return (df.groupby(["run", "group"]).agg(narrators=("narrator", "size"), notes=("notes", "sum"),
                                              semantic_recall=("semantic_recall", "mean"),
                                              strict_recall=("strict_recall", "mean")).round(3).reset_index())


def comparisons(first):
    """The run with the highest mean semantic recall against every other run, on the narrators both scored: mean
    difference, paired sign-flip p-value and Holm-adjusted p-value (section 5); 5 points is the smallest meaningful gap."""
    wide = first.pivot(index="narrator", columns="run", values="semantic_recall")
    top = wide.mean().idxmax()
    rows = []
    for run in wide.columns.drop(top):
        both = wide[[top, run]].dropna()
        rows.append(dict(top=top, run=run, narrators=len(both), difference=float((both[top] - both[run]).mean()),
                         p=E.sign_flip(both[top].to_numpy(), both[run].to_numpy())))
    out = pd.DataFrame(rows, columns=["top", "run", "narrators", "difference", "p"])
    if len(out):
        adjusted = E.holm(dict(zip(out["run"], out["p"])))
        out["p_holm"] = out["run"].map(adjusted)
        out["within_5_points"] = out["difference"] < 0.05
    return out.round(4)


def person_check_flags(status, comps, split):
    """Section 8: the judge missed 90% in round 3, so on the test narrators the top run and every run within 5 points
    of it are scored from people's labels once a person has labeled every pair the judge accepted for them. One line
    per such run that isn't there yet; status is {run: (judge-accepted pairs, how many a person labeled)}."""
    if split != "test":
        return []
    top = comps["top"].iloc[0] if len(comps) else next(iter(status), None)
    close = comps.loc[comps["within_5_points"], "run"].tolist() if len(comps) else []
    lines = [f"  {run} ({'top run' if run == top else f'within 5 points of {top}'}): {labeled} of {accepted} "
             f"judge-accepted pairs person-labeled" for run in [top, *close]
             for accepted, labeled in [status.get(run, (0, 0))] if labeled < accepted]
    if lines:
        lines.insert(0, "PERSON CHECK (section 8): these runs keep the judge's answers until a person has labeled every "
                        "pair the judge accepted for them. Finish their sheets, or draw a part for runs on none "
                        "(judge_collection.py fallback --part N --runs <every run checked so far> <new runs>):")
    return lines


def bias(picks, gold):
    """Picks per note, quote length, cluster mix (JSD vs. the team's) and transcript position, pooled over narrators."""
    lengths = {n: len(C.transcript(n)[0]) for n in gold["narrator"].unique()}
    counts = [(picks["cluster"] == c).sum() for c in C.CLUSTERS], [(gold["cluster"] == c).sum() for c in C.CLUSTERS]
    linked = gold[gold["start"] >= 0]
    return dict(picks_per_note=len(picks) / len(gold),
                quote_words_median=float(picks["quote"].str.split().str.len().median()),
                note_words_median=float(gold["note_text"].str.split().str.len().median()),
                cluster_jsd=E.jsd(*counts),
                position_deciles=E.deciles(picks["start"], picks["narrator"].map(lengths)).round(3).tolist(),
                gold_position_deciles=E.deciles(linked["start"], linked["narrator"].map(lengths)).round(3).tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    args = ap.parse_args()
    gold = C.gold()
    gold = gold[gold["narrator"].isin(C.DEV) == (args.split == "dev")]
    names = set(gold["narrator"])
    pairs, checked = judged(narrators=names), person_checked(narrators=names)
    rows, per_narrator, agreement, status, comps = [], [], {}, {}, pd.DataFrame()
    for path in sorted(PICKS.glob("*.csv")):
        if path.stem.endswith(("_dropped", "_votes")):
            continue
        picks = pd.read_csv(path)
        picks = picks[picks["narrator"].isin(gold["narrator"])]
        if picks.empty:
            continue
        g = gold[gold["narrator"].isin(picks["narrator"])]
        row = dict(run=path.stem, narrators=g["narrator"].nunique(), notes=len(g),
                   provisional_links=int((g["status"] == "provisional").sum()), samples=picks["sample"].nunique())
        for sample, part in picks.groupby("sample"):
            for mult in (3, 1):
                s = E.scores(part, g, mult, pairs.get((path.stem, int(sample)), frozenset())).assign(
                    run=path.stem, sample=sample, cap=mult)
                per_narrator.append(s)
                if sample == picks["sample"].min() and mult == 3:
                    agreement[path.stem] = clusters(part, g, pairs.get((path.stem, int(sample)), frozenset()))
                if sample == picks["sample"].min():
                    for kind in ("strict", "semantic"):
                        col = f"{kind}_recall" if mult == 3 else f"{kind}_f1"
                        mean, lo, hi = E.bootstrap_ci(s[col])
                        row[f"{col}_cap{mult}"] = f"{mean:.3f} [{lo:.3f}, {hi:.3f}]"
        ident = g[g["cluster"] == "Identity Self-Description"]
        if len(ident):
            first = picks["sample"].min()
            s = E.scores(picks[picks["sample"] == first], ident, 3 * len(g) / len(ident),
                         pairs.get((path.stem, int(first)), frozenset()))
            row["identity_strict_recall"] = round(float((s["strict_recall"] * s["notes"]).sum() / s["notes"].sum()), 3)
        if agreement.get(path.stem):
            a = agreement[path.stem]
            row |= dict(cluster_notes=a["matched_notes"], cluster_accuracy=round(a["accuracy"], 3),
                        cluster_kappa=round(a["kappa"], 3), cluster_macro_f1=round(a["macro_f1"], 3))
        status[path.stem] = checked.get((path.stem, int(picks["sample"].min())), (0, 0))
        row["judge_accepted"], row["person_checked"] = status[path.stem]
        if picks["sample"].nunique() > 1:
            row["stability"] = round(float(np.mean([E.stability([list(zip(r["start"], r["end"])) for _, r in part.groupby("sample")])
                                                    for _, part in picks.groupby("narrator")])), 3)
        row |= {k: (round(v, 3) if isinstance(v, float) else v) for k, v in bias(picks, g).items()}
        rows.append(row)
    out = OUT / args.split
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    if per_narrator:
        everything = pd.concat(per_narrator)
        everything.to_csv(out / "per_narrator.csv", index=False)
        first = everything[(everything["cap"] == 3) &
                           (everything["sample"] == everything.groupby("run")["sample"].transform("min"))]
        by_group(first).to_csv(out / "by_group.csv", index=False)
        comps = comparisons(first)
        comps.to_csv(out / "comparisons.csv", index=False)
    (out / "clusters").mkdir(exist_ok=True)
    for run, a in agreement.items():
        if a:
            (out / "clusters" / f"{run}.json").write_text(json.dumps(dict(
                matched_notes=a["matched_notes"], per_cluster_f1=a["per_cluster_f1"],
                confusion=a["confusion"].to_dict(orient="index")), indent=1))
    (out / "judged_pairs.json").write_text(json.dumps(dict(count=len(frozenset().union(*pairs.values())))))
    versus = judge_vs_person(narrators=names)
    if versus.get("accepted_checked") or versus.get("rejected_checked"):
        (out / "judge_vs_person.json").write_text(json.dumps(versus))
        print(f"person checks: {versus['accepted_confirmed']} of {versus['accepted_checked']} judge-accepted pairs "
              f"confirmed; {versus['rejected_but_same_fact']} of {versus['rejected_checked']} judge-rejected pairs "
              f"were the same fact after all")
    print(pd.DataFrame(rows).T.to_string())
    for line in person_check_flags(status, comps, args.split):  # last, so the long table doesn't hide them
        print(line)


if __name__ == "__main__":
    main()

"""Score pipelines' picks against the hand-picked notes (docs/data_expansion.md, section 5) for dev or test narrators.

Reads outputs/collection/picks/<pipeline>_<model>.csv and, when present, judge decisions in
outputs/collection/judged.csv with each run's candidate pairs in judge_candidates.csv (judge_collection.py run).
Writes outputs/collection_eval/<split>/.
"""
import argparse
import json

import numpy as np
import pandas as pd

from averagemeout import collection as C
from averagemeout import collection_eval as E
from averagemeout.data import OUTPUTS

PICKS, OUT = OUTPUTS / "collection" / "picks", OUTPUTS / "collection_eval"


def judged(folder=OUTPUTS / "collection"):
    """{(run, sample): the judge's yes pairs among that run's own candidates}, so a run's semantic score never depends on
    which other runs were judged."""
    if not (folder / "judged.csv").exists() or not (folder / "judge_candidates.csv").exists():
        return {}
    j = pd.read_csv(folder / "judged.csv")
    j = j[j["same_fact"].astype(str).str.lower().isin(["true", "yes", "1"])]
    yes = set(zip(j["narrator"], j["start"], j["end"], j["sheet_row"]))
    c = pd.read_csv(folder / "judge_candidates.csv")
    return {(run, int(sample)): frozenset(t for t in zip(part["narrator"], part["start"], part["end"], part["sheet_row"])
                                          if t in yes) for (run, sample), part in c.groupby(["run", "sample"])}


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
    pairs = judged()
    rows, per_narrator = [], []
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
        if picks["sample"].nunique() > 1:
            row["stability"] = round(float(np.mean([E.stability([list(zip(r["start"], r["end"])) for _, r in part.groupby("sample")])
                                                    for _, part in picks.groupby("narrator")])), 3)
        row |= {k: (round(v, 3) if isinstance(v, float) else v) for k, v in bias(picks, g).items()}
        rows.append(row)
    out = OUT / args.split
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    if per_narrator:
        pd.concat(per_narrator).to_csv(out / "per_narrator.csv", index=False)
    (out / "judged_pairs.json").write_text(json.dumps(dict(count=len(frozenset().union(*pairs.values())))))
    print(pd.DataFrame(rows).T.to_string())


if __name__ == "__main__":
    main()

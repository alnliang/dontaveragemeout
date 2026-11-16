"""Build and score the finalists' blind check for the notes data expansion (docs/data_expansion.md, section 5; rule 6.2 needs it).

Action build writes data/expansion/blind_check.csv, with about 40 pipeline-only picks per finalist (capped picks that match no hand-picked note) shuffled with about 10 hand-picked notes' source spans, and blind_check_key.csv, which says where each item came from. The sheet shows neither. Make the cards with review_sheets.py build blind and read the answers back with apply blind. Action score compares each finalist's acceptance rate with the hand-picked controls' rate (rule 6.2 needs at least 0.8x) and how often the labelers' cluster matches the pipeline's.

Names:
    EXP: folder of expansion data.
    SHEET: the blind sheet file.
    KEY_FILE: the key file saying where each item came from.
    SPAN: columns that identify a span.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from averagemeout import collection as C
from averagemeout import collection_eval as E
from averagemeout.data import ROOT, read_csv_exact

sys.path.insert(0, str(Path(__file__).parent))
import evaluate_collection as EV  # noqa: E402

EXP = ROOT / "data" / "expansion"
SHEET, KEY_FILE = EXP / "blind_check.csv", EXP / "blind_check_key.csv"
SPAN = ["narrator", "start", "end"]


def pipeline_only(picks, gold, judged=frozenset()):
    """Takes:
        picks: DataFrame, one run's picks.
        gold: DataFrame of hand-picked notes.
        judged: set of (narrator, start, end, sheet_row) keys the judge said state the same fact as a note.
    Returns:
        DataFrame: the picks that match no hand-picked note.
    Purpose:
        Keeps a run's first sample, cut to each narrator's top-scored picks (at most three times that narrator's hand-picked note count), and drops the picks that match a hand-picked note strictly or by the judge.
    Variables:
        top: the capped picks.
        found: indices of picks that match a note.
        i: pick index.
        _: ignored match detail.
    """
    picks = picks[picks["sample"] == picks["sample"].min()]
    top = E.capped(picks, gold, 3)
    found = {i for i, _ in E.matches(top, gold, judged)["semantic"]}
    return top.drop(index=list(found))


def build(runs, gold, judged, per_run, controls, seed=618):
    """Takes:
        runs: list of str, finalist run names.
        gold: DataFrame of hand-picked notes.
        judged: dict of already-judged matches.
        per_run: int, picks per run.
        controls: int, hand-picked notes to add.
        seed: int, random seed.
    Returns:
        tuple (sheet, key): the shuffled sheet without sources, and the key with each item's source and cluster.
    Purpose:
        Mixes pipeline picks and hand-picked controls into one shuffled list.
    Variables:
        rng: random generator.
        items: collected items.
        run: one finalist name.
        picks: that run's picks.
        only: pipeline-only picks.
        take: the sampled picks.
        r: one pick row.
        linked: hand-picked notes with a span.
        notes: sampled controls.
        df: all items merged by span.
        d: the table inside the numbering step.
        sheet: the output sheet.
    """
    rng = np.random.default_rng(seed)
    items = []
    for run in runs:
        picks = pd.read_csv(EV.PICKS / f"{run}.csv")
        picks = picks[picks["narrator"].isin(gold["narrator"])]
        only = pipeline_only(picks, gold, judged.get((run, int(picks["sample"].min())), frozenset()))
        take = only.iloc[rng.permutation(len(only))[:per_run]]
        items += [dict(narrator=r.narrator, start=int(r.start), end=int(r.end), source=run, source_cluster=r.cluster)
                  for r in take.itertuples()]
    linked = gold[gold["start"] >= 0]
    notes = linked.iloc[rng.permutation(len(linked))[:controls]]
    items += [dict(narrator=r.narrator, start=int(r.start), end=int(r.end), source="hand-picked",
                   source_cluster=r.cluster) for r in notes.itertuples()]
    df = pd.DataFrame(items)
    # a span two finalists both picked is shown once and counts for both
    df = df.groupby(SPAN, as_index=False, sort=False).agg(source=("source", ",".join),
                                                          source_cluster=("source_cluster", "first"))
    df = df.iloc[rng.permutation(len(df))].reset_index(drop=True).assign(item=lambda d: d.index + 1)
    sheet = df[["item"] + SPAN].assign(include="", cluster="")
    return sheet, df[["item"] + SPAN + ["source", "source_cluster"]]


def score(sheet, key):
    """Takes:
        sheet: DataFrame with the people's answers.
        key: DataFrame saying where each item came from.
    Returns:
        DataFrame with one row per source: answered, included, rate, ratio to hand-picked, cluster agreement, pass flag.
    Purpose:
        Computes each finalist's acceptance rate against the controls.
    Variables:
        df: answers joined with the key.
        d: the table inside the split step.
        control: acceptance rate of hand-picked notes.
        rows: output rows.
        source: one source name.
        part: its answered items.
        yes: its accepted items.
        rate: its acceptance rate.
        out: the output table.
    """
    df = key.merge(sheet[["item", "include", "cluster"]], on="item")
    df = df[df["include"].isin(["y", "n"])].assign(source=lambda d: d["source"].str.split(",")).explode("source")
    control = (df[df["source"] == "hand-picked"]["include"] == "y").mean()
    rows = []
    for source, part in df.groupby("source"):
        yes = part[part["include"] == "y"]
        rate = float((part["include"] == "y").mean())
        rows.append(dict(source=source, answered=len(part), included=len(yes), rate=round(rate, 3),
                         ratio_to_hand_picked=round(rate / control, 3) if control else np.nan,
                         same_cluster=round(float((yes["cluster"] == yes["source_cluster"]).mean()), 3) if len(yes) else np.nan))
    out = pd.DataFrame(rows)
    out["passes_0_8x"] = np.where(out["source"] == "hand-picked", "", out["ratio_to_hand_picked"] >= 0.8)
    return out


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing.
    Purpose:
        Runs build or score from the command line.
    Errors:
        SystemExit when the sheet already exists (it holds people's answers) or when --runs is missing for build.
    Variables:
        ap: the argument parser.
        args: the parsed arguments.
        gold: hand-picked notes of the chosen split.
        sheet: the blind sheet.
        key: the key table.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["build", "score"])
    ap.add_argument("--runs", nargs="+", help="build: the finalists, as picks file names (e.g. P5 P4-selector_opus)")
    ap.add_argument("--per-run", type=int, default=40)
    ap.add_argument("--controls", type=int, default=10)
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    args = ap.parse_args()
    if args.action == "score":
        print(score(read_csv_exact(SHEET), read_csv_exact(KEY_FILE)).to_string(index=False))
        return
    if SHEET.exists():
        raise SystemExit(f"{SHEET} exists; it holds people's answers")
    if not args.runs:
        raise SystemExit("name the finalists with --runs")
    gold = C.gold()
    gold = gold[gold["narrator"].isin(C.DEV) == (args.split == "dev")]
    sheet, key = build(args.runs, gold, EV.judged(narrators=set(gold["narrator"])), args.per_run, args.controls)
    sheet.to_csv(SHEET, index=False)
    key.to_csv(KEY_FILE, index=False)
    print(f"wrote {len(sheet)} items to {SHEET} ({(key['source'] == 'hand-picked').sum()} hand-picked); "
          f"next: review_sheets.py build blind")


if __name__ == "__main__":
    main()

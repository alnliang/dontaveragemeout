"""Build a per-narrator table of manhood and womanhood axis scores for the pronoun supporting run.

This belongs to Experiment 1 (representation comparison: manhood and womanhood measurements fitted on calibration statements).
A logit is a raw score before it is turned into a probability. For each narrator it lists the scores of the self-description (I),
the self-description plus a pronoun note (IA) and the pronoun note alone (P), and the shift from I to IA.
It reads outputs/experiments/pronouns_<split>/conditions.csv and outputs/identity_axes/pronouns_<split>.csv,
and writes outputs/identity_axes/pronouns_<split>_readout.csv. It is descriptive only: there are 7 gold and 11 silver narrators,
and a pronoun note alone is outside the calibration wording.
Names:
    MEASURES: the three score columns read for each condition (manhood, womanhood and their difference).
"""
import argparse
from pathlib import Path

import pandas as pd

from averagemeout.data import OUTPUTS, read_csv_exact

MEASURES = ("axis_manhood_logit", "axis_womanhood_logit", "axis_difference_logit")


def readout(conditions, scores):
    """Takes:
        conditions: table with one row per narrator and condition (group_id, condition, text_id, text, speaker_name, split).
        scores: table of axis scores per text_id, with the MEASURES columns.
    Returns:
        pandas.DataFrame with one row per narrator: the pronoun note, the scores for I, IA and P, and the IA minus I shift.
    Purpose:
        Puts the scores of the three conditions of each narrator side by side and computes the shift caused by the pronoun note.
    Errors:
        A missing condition or text_id raises KeyError, which stops the run.
    Variables:
        s: numeric scores indexed by text_id.
        rows: list of output rows, one per narrator.
        gid: group id of one narrator.
        g: the condition rows of that narrator.
        c: the same rows indexed by condition name.
        row: the output row being built.
        m: the name of one score column.
        v: scores of that column for I, IA and P.
        k: a condition name.
    """
    s = scores.set_index("text_id")[list(MEASURES)].apply(pd.to_numeric)
    rows = []
    for gid, g in conditions.groupby("group_id", sort=False):
        c = g.set_index("condition")
        row = {"speaker_name": g.speaker_name.iloc[0], "split": g.split.iloc[0], "pronoun_note": c.loc["P", "text"]}
        for m in MEASURES:
            v = {k: s.loc[c.loc[k, "text_id"], m] for k in ("I", "IA", "P")}
            row |= {f"{m}_{k}": v[k] for k in v} | {f"{m}_shift_IA_minus_I": v["IA"] - v["I"]}
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing.
    Purpose:
        Reads the conditions and scores of one split, builds the readout table, and writes it as CSV.
    Variables:
        ap: the argument parser.
        a: parsed options (the split name).
        cond: the conditions table.
        scores: the axis scores table.
        out: the readout table.
        path: the output CSV path.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", required=True, choices=("dev", "heldout", "silver"))
    a = ap.parse_args()
    cond = read_csv_exact(OUTPUTS / "experiments" / f"pronouns_{a.split}" / "conditions.csv")
    scores = read_csv_exact(OUTPUTS / "identity_axes" / f"pronouns_{a.split}.csv")
    out = readout(cond, scores)
    path = OUTPUTS / "identity_axes" / f"pronouns_{a.split}_readout.csv"
    out.to_csv(path, index=False)
    print(f"{len(out)} narrators -> {path}")


if __name__ == "__main__":
    main()

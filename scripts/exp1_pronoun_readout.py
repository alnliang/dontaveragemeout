"""Pronouns as a supporting condition: per narrator, the manhood/womanhood axis scores of the self-description (I),
the self-description plus pronoun note (IA) and the pronoun note alone (P), and the I->IA shift.

Reads outputs/experiments/pronouns_<split>/conditions.csv and the frozen-axis scores of its cache
(outputs/identity_axes/pronouns_<split>.csv). Writes outputs/identity_axes/pronouns_<split>_readout.csv.
Descriptive only: n is 7 gold and 11 silver narrators, and a pronoun note alone is outside the calibration wording."""
import argparse
from pathlib import Path

import pandas as pd

from averagemeout.data import OUTPUTS, read_csv_exact

MEASURES = ("axis_manhood_logit", "axis_womanhood_logit", "axis_difference_logit")


def readout(conditions, scores):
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

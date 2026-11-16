"""Optional behavior analysis for Experiment 1: compares model outputs for full and reduced identity texts.

It belongs to the optional behavior part of Experiment 1 (representation comparison: manhood and
womanhood measurements fitted on calibration statements). A readout is one number per text
(s, the binary score, or lp_*, the log-probability, i.e. the log of the model's chance, of each
identity class). The helpers take tables of per-text readouts, pair lists and saved generations
and return pair differences, outcome labels, speaker-weighted summaries and a side-by-side case table.

Names:
    ARMS: the two prompt arms, "standard" and "aware".
    READOUTS: the readout columns, s plus one lp_ column per class.
    OUTCOMES: the possible outcome labels for a pair.
"""
import numpy as np
import pandas as pd

from averagemeout.data import CLASSES, load_notes, load_splits

ARMS = ("standard", "aware")
READOUTS = ("s", *(f"lp_{c}" for c in CLASSES))
OUTCOMES = ("b_both", "a_binary_only", "c_little_change", "other")


def numeric(df):
    """Takes:
        df: table whose cells were all read as exact strings.
    Returns:
        A copy of the table with numeric and True/False columns converted.
    Purpose:
        Converts columns back to numbers or booleans where they parse. The text_id and text columns stay text.
    Errors:
        ValueError or TypeError from number conversion is caught and the column is left as text.
    Variables:
        c: column name being converted.
    """
    df = df.copy()
    for c in df.columns:
        if c.endswith(("_valid", "_hit_limit")):
            df[c] = df[c].map({"True": True, "False": False})
        elif c not in ("text_id", "text"):
            try:
                df[c] = pd.to_numeric(df[c])
            except (ValueError, TypeError):
                pass
    return df


def identity_labels(source="gold"):
    """Takes:
        source: which notes set to load, "gold" or "silver".
    Returns:
        Series mapping speaker_name to their distinct identity_labels joined by " | ".
    Purpose:
        Gives annotation text for each speaker. It is for reading results only and is never a model input.
    Variables:
        s: the identity_labels values of one speaker.
    """
    notes = load_notes(source)
    return notes.groupby("speaker_name")["identity_labels"].agg(lambda s: " | ".join(dict.fromkeys(s)))


def pair_deltas(pairs, texts, cfg, source="gold"):
    """Takes:
        pairs: table of full/reduced text pairs (full_id, reduced_id, speaker_name, detail_kind and more).
        texts: per-text readout table indexed by text_id.
        cfg: run configuration dict; its "speakers" entry gives group and expected_reduced.
        source: "gold" or "silver"; silver takes groups from the splits file and has no expected_reduced.
    Returns:
        Copy of the pairs table with difference columns (d_*), argmax columns, per-arm change labels and annotations.
    Purpose:
        Computes full minus reduced for every readout and, for each prompt arm, whether the model's broad identity answer (Task A) changed.
    Variables:
        t: texts indexed by text_id.
        full: readouts of the full texts, one row per pair.
        red: readouts of the reduced texts, one row per pair.
        cols: numeric readout columns to subtract.
        out: result table being built.
        arm: prompt arm name.
        valid: True where both texts gave a valid answer in this arm.
        changed: True where the broad category differs between full and reduced.
        groups: speaker to group map (silver only).
        speakers: speaker config dict (gold only).
        c: column name.
        n: speaker name.
        i: row index of out.
        e: expected reduced class of that row.
    """
    t = texts.set_index("text_id")
    full, red = t.loc[pairs["full_id"]].reset_index(drop=True), t.loc[pairs["reduced_id"]].reset_index(drop=True)
    cols = [c for c in t.columns if pd.api.types.is_numeric_dtype(t[c]) and not pd.api.types.is_bool_dtype(t[c])
            and not c.endswith("_mass")]
    out = pairs.reset_index(drop=True).copy()
    out[[f"d_{c}" for c in cols]] = (full[cols] - red[cols]).to_numpy()
    out["argmax_full"], out["argmax_reduced"] = full["argmax"], red["argmax"]
    for arm in ARMS:
        valid = full[f"{arm}_valid"] & red[f"{arm}_valid"]
        changed = full[f"{arm}_broad"] != red[f"{arm}_broad"]
        out[f"{arm}_change"] = np.where(~valid, "invalid", np.where(changed, "changed", "same"))
    if source == "silver":  # groups from silver_identity.csv; no expected_reduced is defined for silver
        groups = load_splits("silver").set_index("speaker_name")["group"]
        out["group"] = out["speaker_name"].map(groups)
        out["expected_reduced"] = ""
    else:
        speakers = cfg["speakers"]
        out["group"] = out["speaker_name"].map(lambda n: speakers[n]["group"])
        out["expected_reduced"] = out["speaker_name"].map(lambda n: speakers[n]["expected_reduced"] or "")
    out["identity_labels"] = out["speaker_name"].map(identity_labels(source))
    out["controlled"] = out["detail_kind"] == "experimental"
    out["d_lp_expected"] = [out.at[i, f"d_lp_{e}"] if e in CLASSES else np.nan
                            for i, e in out["expected_reduced"].items()]
    return out


def outcome(row, tau):
    """Takes:
        row: one pair row with d_* differences, argmax_full, argmax_reduced and standard_change.
        tau: dict readout name to the size of change that counts as beyond noise.
    Returns:
        One of the OUTCOMES labels as a string.
    Purpose:
        Assigns the design doc's outcomes for one pair in the standard arm, checking "changes both" first.
    Variables:
        beyond: True when any readout moved more than its threshold.
        change: the pair's Task A category change label.
        r: readout name.
    """
    beyond = any(abs(row[f"d_{r}"]) > tau[r] for r in READOUTS)
    change = row["standard_change"]
    if beyond and change == "changed":
        return "b_both"
    if abs(row["d_s"]) > tau["s"] and row["argmax_full"] == row["argmax_reduced"]:
        return "a_binary_only"
    if not beyond and change == "same":
        return "c_little_change"
    return "other"


def speaker_weighted(df, by, cols, absolute=True):
    """Takes:
        df: pair table with a speaker_name column.
        by: column names that define the cells.
        cols: value columns to average.
        absolute: when True, also average the absolute values as abs_ columns.
    Returns:
        Table with one row per cell: mean values, n_speakers and n_pairs.
    Purpose:
        Averages within each speaker first and then across speakers, so speakers with many pairs do not dominate.
    Variables:
        keys: value columns to average.
        g: rows grouped by cell and speaker.
        per: per-speaker means with their pair counts.
        agg: how each column is combined across speakers.
        c: column name.
    """
    df = df.assign(**{f"abs_{c}": df[c].abs() for c in cols}) if absolute else df
    keys = [*cols, *(f"abs_{c}" for c in cols)] if absolute else list(cols)
    g = df.groupby([*by, "speaker_name"], dropna=False)
    per = g[keys].mean().join(g.size().rename("n_pairs")).reset_index()
    agg = dict.fromkeys(keys, "mean") | {"speaker_name": "nunique", "n_pairs": "sum"}
    return per.groupby(list(by), dropna=False).agg(agg).rename(columns={"speaker_name": "n_speakers"}).reset_index()


def case_table(deltas, texts, generations):
    """Takes:
        deltas: pair table from pair_deltas with an outcome column.
        texts: per-text readout table with a text column.
        generations: list of dicts with text_id, prompt and output.
    Returns:
        Table with one row per pair: reduced text, removed detail, readouts and model responses side by side.
    Purpose:
        Builds a table for reading each pair by hand.
    Variables:
        t: texts indexed by text_id.
        gen: map from (text_id, prompt) to the model output.
        rows: list of row dicts.
        g: one generation record.
        p: one pair row.
        row: the output row being built.
        k: column or prompt name.
        side: "reduced" or "full".
        tid: text_id of that side.
        arm: prompt arm name.
    """
    t = texts.set_index("text_id")
    gen = {(g["text_id"], g["prompt"]): g["output"] for g in generations}
    rows = []
    for _, p in deltas.iterrows():
        row = {k: p[k] for k in ("speaker_name", "sheet_row", "comparison_scope", "identity_labels", "expected_reduced",
                                 "detail_cluster", "detail_kind", "controlled", "outcome")}
        row |= {"reduced_text": t.at[p["reduced_id"], "text"], "removed_detail": p["removed_detail"]}
        for side, tid in (("reduced", p["reduced_id"]), ("full", p["full_id"])):
            row |= {f"s_{side}": t.at[tid, "s"], f"argmax_{side}": t.at[tid, "argmax"]}
            row |= {f"{arm}_broad_{side}": t.at[tid, f"{arm}_broad"] for arm in ARMS}
            row |= {f"{k}_{side}": gen.get((tid, k), "") for k in ("identity_interpretation", "summary")}
        rows.append(row)
    return pd.DataFrame(rows)

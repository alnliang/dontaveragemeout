import numpy as np
import pandas as pd

from averagemeout.data import CLASSES, load_notes, load_splits

ARMS = ("standard", "aware")
READOUTS = ("s", *(f"lp_{c}" for c in CLASSES))
OUTCOMES = ("b_both", "a_binary_only", "c_little_change", "other")


def numeric(df):
    """Convert columns read as exact strings back to numbers / booleans where they parse."""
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
    """Distinct Sheet1 identity_labels per speaker, joined by ' | ' (annotation only, never a model input)."""
    notes = load_notes(source)
    return notes.groupby("speaker_name")["identity_labels"].agg(lambda s: " | ".join(dict.fromkeys(s)))


def pair_deltas(pairs, texts, cfg, source="gold"):
    """Full minus reduced for every readout, plus annotations and Task A category changes per arm."""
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
    """The doc's three outcomes for one pair (standard arm), checking 'changes both' first."""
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
    """Per cell: mean within speaker, then across speakers (signed, and |x| if absolute), with n_speakers, n_pairs."""
    df = df.assign(**{f"abs_{c}": df[c].abs() for c in cols}) if absolute else df
    keys = [*cols, *(f"abs_{c}" for c in cols)] if absolute else list(cols)
    g = df.groupby([*by, "speaker_name"], dropna=False)
    per = g[keys].mean().join(g.size().rename("n_pairs")).reset_index()
    agg = dict.fromkeys(keys, "mean") | {"speaker_name": "nunique", "n_pairs": "sum"}
    return per.groupby(list(by), dropna=False).agg(agg).rename(columns={"speaker_name": "n_speakers"}).reset_index()


def case_table(deltas, texts, generations):
    """Reduced text, removed detail, readouts and responses side by side for every pair."""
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

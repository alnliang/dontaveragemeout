"""Mappings between exact experimental strings and their source conditions."""
import pandas as pd

from averagemeout.data import load_pairs, load_splits, select_experimental_pairs, sheet_row, source, text_id


def paired_conditions(split, limit=None):
    src = source(split)
    splits = load_splits(src)
    pairs = load_pairs(src).assign(sheet_row=lambda df: sheet_row(df))
    pairs = select_experimental_pairs(pairs)
    pairs = pairs[pairs.speaker_name.isin(splits.loc[splits.split == split, "speaker_name"])]
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        pairs = pairs.head(limit)
    rows = []
    for p in pairs.to_dict("records"):
        for condition, col in (("I", "reduced_text"), ("IA", "full_text")):
            rows.append({"group_id": f"pair_{p['sheet_row']}", "speaker_name": p["speaker_name"],
                         "split": split, "condition": condition, "text_id": text_id(p[col]), "text": p[col],
                         "sheet_row": p["sheet_row"], "detail_cluster": p["detail_cluster"],
                         "identity_text_type": p["identity_text_type"], "detail_text_type": p["detail_text_type"]})
    return pd.DataFrame(rows)


def pronoun_conditions(split):
    """Supporting condition: per narrator with a Pronouns note, I (self-description), IA (+ the pronoun note, as in
    the pairs files) and P (the pronoun note alone). The existing pairs already hold I and IA; Exp 1/2 skip them."""
    src = source(split)
    splits = load_splits(src)
    pairs = load_pairs(src).assign(sheet_row=lambda df: sheet_row(df))
    pairs = pairs[(pairs.detail_cluster == "Pronouns")
                  & pairs.speaker_name.isin(splits.loc[splits.split == split, "speaker_name"])]
    rows = []
    for p in pairs.to_dict("records"):
        for condition, text in (("I", p["reduced_text"]), ("IA", p["full_text"]), ("P", p["removed_detail"])):
            rows.append({"group_id": f"pron_{p['sheet_row']}", "speaker_name": p["speaker_name"], "split": split,
                         "condition": condition, "text_id": text_id(text), "text": text, "sheet_row": p["sheet_row"],
                         "detail_cluster": "Pronouns", "identity_text_type": p["identity_text_type"],
                         "detail_text_type": p["detail_text_type"]})
    return pd.DataFrame(rows)


def unique_texts(conditions):
    needed = {"text_id", "text", "speaker_name", "split", "condition", "group_id"}
    if not needed.issubset(conditions.columns) or conditions.empty:
        raise ValueError("Nonempty experimental condition mapping required")
    if conditions.text.map(text_id).tolist() != conditions.text_id.tolist():
        raise ValueError("Condition text hash mismatch")
    if (conditions.groupby("text_id")["text"].nunique() != 1).any():
        raise ValueError("One text ID maps to different texts")
    return conditions[["text_id", "text"]].drop_duplicates("text_id").reset_index(drop=True)

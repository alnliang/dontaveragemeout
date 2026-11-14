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


NEUTRAL_PREFIXES = ("I bike to the farmers market on Saturdays", '"My sibling and I share a streaming account."',
                    "I'm terrible at remembering birthdays.")  # first three test-split fillers in calibration.csv
FILLERS = ("I've been learning to juggle", '"My favorite snack is popcorn with too much salt."',
           "I keep my desk tidier than my closet.")  # test-split fillers 4-6: bland, disjoint from NEUTRAL_PREFIXES


def detail_only_conditions(split, root=None, limit=None):
    """Inputs for the cancel-vs-dimension decomposition. Per unique Exp 2 detail A: A0 (detail alone), N<k>A (neutral
    sentence k + detail) and, per identity-detail pair, IA (the Exp 2 identity + detail text). Per unique identity I:
    I and IF<j> (identity + bland filler j). Once per split: N<k> (neutral sentence), F<j> (filler alone) and N<k>F<j>.
    `detail` is the suffix of the text that is the added sentence (the span read at the detail tokens); it is empty
    for a bare identity. Details and identities come from the Exp 2 cases (data/derived/combinations/<split>)."""
    from pathlib import Path
    root = Path(root) if root else Path(__file__).resolve().parents[1] / "data" / "derived" / "combinations" / split
    cases = pd.read_csv(root / "cases.csv", dtype=str, keep_default_na=False)
    cond = pd.read_csv(root / "conditions.csv", dtype=str, keep_default_na=False)
    texts = cond.set_index(["group_id", "condition"])["text"]
    long = pd.concat([cases.assign(side=s, detail_id=cases[f"{s}_detail_id"], detail=cases[f"{s}_text"],
                                   ia=[texts[(g, s.upper())] for g in cases.group_id])
                      [["speaker_name", "baseline_id", "identity_text", "detail_id", "detail", "ia"]] for s in ("a", "b")])
    if long.groupby("detail_id")["detail"].nunique().max() > 1:
        raise ValueError("One detail id maps to different texts")
    det = long.drop_duplicates(["detail_id", "speaker_name"])
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        det = det.head(limit)
    keep = long[long.detail_id.isin(det.detail_id) & long.speaker_name.isin(det.speaker_name)]
    rows = []

    def add(group, speaker, condition, detail_id, identity_id, text, detail):
        rows.append({"group_id": group, "speaker_name": speaker, "split": split, "condition": condition,
                     "text_id": text_id(text), "text": text, "detail_id": detail_id, "identity_id": identity_id,
                     "detail": detail})

    for d in det.to_dict("records"):
        g = f"det_{d['detail_id']}"
        add(g, d["speaker_name"], "A0", d["detail_id"], "", d["detail"], d["detail"])
        for k, n in enumerate(NEUTRAL_PREFIXES, 1):
            add(g, d["speaker_name"], f"N{k}A", d["detail_id"], "", f"{n}\n\n{d['detail']}", d["detail"])
    for d in keep.drop_duplicates(["baseline_id", "detail_id"]).to_dict("records"):
        add(f"ia_{d['baseline_id']}_{d['detail_id']}", d["speaker_name"], "IA", d["detail_id"], d["baseline_id"],
            d["ia"], d["detail"])
    for d in keep.drop_duplicates("baseline_id").to_dict("records"):
        g = f"id_{d['baseline_id']}"
        add(g, d["speaker_name"], "I", "", d["baseline_id"], d["identity_text"], "")
        for j, f in enumerate(FILLERS, 1):
            add(g, d["speaker_name"], f"IF{j}", "", d["baseline_id"], f"{d['identity_text']}\n\n{f}", f)
    for k, n in enumerate(NEUTRAL_PREFIXES, 1):
        add(f"neutral_{k}", "", f"N{k}", "", "", n, n)
        for j, f in enumerate(FILLERS, 1):
            add(f"neutral_{k}", "", f"N{k}F{j}", "", "", f"{n}\n\n{f}", f)
    for j, f in enumerate(FILLERS, 1):
        add(f"filler_{j}", "", f"F{j}", "", "", f, f)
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

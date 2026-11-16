"""Build the exact input texts and condition tables for the extra experiment runs.

This is shared code used by Experiment 1 and Experiment 2 runs and the extras runner (pairs, pronoun and detail-only inputs).
Each function returns a table with one row per condition text: group id, speaker, split, condition label, text id, text and some metadata.
Inputs are the pairs data for a split and, for the detail-only runs, the Experiment 2 cases.csv and conditions.csv under data/derived/combinations/<split>.
Output is a pandas table that scripts/extract_experiment_activations.py turns into activations, and a check that each text maps to one text id.
Names:
    NEUTRAL_PREFIXES: three neutral sentences placed before a detail as a control.
    FILLERS: three bland sentences added after an identity text as a control.
"""
import pandas as pd

from averagemeout.data import load_pairs, load_splits, select_experimental_pairs, sheet_row, source, text_id


def paired_conditions(split, limit=None):
    """Takes:
        split: dev, heldout or silver.
        limit: optional number of first pairs to keep (for smoke runs).
    Returns:
        A table with two rows per pair: I (identity text alone) and IA (identity plus detail).
    Purpose:
        Build the I and IA inputs for the pairs run from the experimental pairs of one split.
    Errors:
        ValueError when limit is below 1. The run stops.
    Variables:
        src: the data source name for the split.
        splits: speaker to split table.
        pairs: the experimental pairs of this split.
        rows: the output rows being collected.
        p: one pair as a dict.
        col: the pair column that holds the text of the condition.
        df: the pairs table, used to compute sheet row numbers.
    """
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
    """Takes:
        split: dev, heldout or silver.
    Returns:
        A table with three rows for each narrator who has a Pronouns note: I, IA and P.
    Purpose:
        Build the pronoun inputs: I (self-description), IA (plus the pronoun note, as in the pairs files) and P (the pronoun note alone).
        The pairs files already hold I and IA for these narrators, but Experiments 1 and 2 leave Pronouns pairs out because they are not experimental details.
    Variables:
        src: the data source name for the split.
        splits: speaker to split table.
        pairs: the pairs rows whose detail cluster is Pronouns.
        rows: the output rows being collected.
        p: one pair as a dict.
        df: the pairs table, used to compute sheet row numbers.
    """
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
    """Takes:
        split: dev, heldout or silver.
        root: folder that holds cases.csv and conditions.csv; default data/derived/combinations/<split>.
        limit: optional number of first details to keep (for smoke runs).
    Returns:
        A table of condition texts with extra columns detail_id, identity_id and detail (the added sentence, empty for a bare identity).
    Purpose:
        Build the detail-only inputs from the Experiment 2 cases. Per unique detail A: A0 (detail alone) and N<k>A (neutral sentence k, then the detail).
        Per identity-detail pair: IA. Per identity I: I and IF<j> (identity plus bland filler j).
        Once per split: N<k>, F<j> and N<k>F<j>.
    Errors:
        ValueError when limit is below 1 or one detail id maps to different texts. The run stops.
    Variables:
        cases: the Experiment 2 cases table.
        cond: the Experiment 2 conditions table.
        texts: lookup from (group_id, condition) to text.
        long: one row per detail side (A or B) of every case.
        s: side letter a or b.
        g: a group id.
        det: the first row of each unique detail and speaker.
        keep: rows of long that belong to the kept details and speakers.
        rows: the output rows being collected.
        d: one row as a dict.
        k: index of a neutral sentence.
        n: a neutral sentence.
        j: index of a filler.
        f: a filler sentence.
    """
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
        """Takes:
            group: group id of the row.
            speaker: speaker name, or empty for shared texts.
            condition: condition label.
            detail_id: id of the detail, or empty.
            identity_id: id of the identity text, or empty.
            text: the full input text.
            detail: the added sentence span, or empty.
        Returns:
            Nothing.
        Purpose:
            Append one condition row to the shared rows list.
        """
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
    """Takes:
        conditions: a condition table with text_id, text, speaker_name, split, condition and group_id.
    Returns:
        A table of the unique (text_id, text) pairs, with a fresh index.
    Purpose:
        List each distinct text once, so the model reads every text a single time.
    Errors:
        ValueError when columns are missing or the table is empty, a text_id does not match its text, or one text_id maps to different texts. The run stops.
    """
    needed = {"text_id", "text", "speaker_name", "split", "condition", "group_id"}
    if not needed.issubset(conditions.columns) or conditions.empty:
        raise ValueError("Nonempty experimental condition mapping required")
    if conditions.text.map(text_id).tolist() != conditions.text_id.tolist():
        raise ValueError("Condition text hash mismatch")
    if (conditions.groupby("text_id")["text"].nunique() != 1).any():
        raise ValueError("One text ID maps to different texts")
    return conditions[["text_id", "text"]].drop_duplicates("text_id").reset_index(drop=True)

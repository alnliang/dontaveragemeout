"""Prepare exact single-detail inputs for Experiment 3 without requiring a detail pair.

The eligibility checks follow Experiment 2, but each eligible detail is kept even
when its narrator has no second detail to combine with it. No model scores enter
selection. The original notes and identity descriptions are never rewritten.
"""
import re

import pandas as pd

from averagemeout.data import select_experimental_pairs, text_id
from averagemeout.exp2_composition import _review_map, stable_id
from averagemeout.experimental_inputs import FILLERS, NEUTRAL_PREFIXES


CONDITION_COLUMNS = ["group_id", "speaker_name", "split", "condition", "text_id", "text",
                     "detail_id", "identity_id", "detail", "review_status"]
DETAIL_COLUMNS = ["detail_id", "speaker_name", "split", "identity_id", "identity_text", "detail_text",
                  "identity_text_type", "detail_text_type", "comparison_scope", "detail_cluster",
                  "sheet_rows", "source_note_rows", "decision", "preserves_identity_meaning", "review_status"]
EXCLUSION_COLUMNS = ["speaker_name", "identity_id", "detail_id", "sheet_rows", "reason"]
_CONDITION = re.compile(r"^(?:I|IA|A0|IF[1-9][0-9]*|N[1-9][0-9]*(?:A|F[1-9][0-9]*)?|F[1-9][0-9]*)$")


def validate_detail_conditions(conditions, split=None):
    """Reject mismatched text IDs, detail spans, duplicate roles, or mixed splits.

This is input validation for the extractor; the analysis separately checks that
every identity/detail has the complete set of comparison controls.
"""
    missing = set(CONDITION_COLUMNS) - set(conditions.columns)
    if missing or conditions.empty:
        raise ValueError(f"Nonempty detail conditions require columns {sorted(missing)}")
    if conditions[CONDITION_COLUMNS].isna().any().any():
        raise ValueError("Detail condition fields must be strings, not missing values")
    for column in CONDITION_COLUMNS:
        if not conditions[column].map(lambda value: isinstance(value, str)).all():
            raise ValueError(f"Detail condition {column} must contain exact strings")
    if not conditions["text"].str.strip().ne("").all():
        raise ValueError("Detail condition texts cannot be empty")
    if conditions["text"].map(text_id).tolist() != conditions["text_id"].tolist():
        raise ValueError("Detail condition text_id does not match exact text")
    if conditions["split"].nunique() != 1 or not set(conditions["split"]) <= {"dev", "heldout", "silver"}:
        raise ValueError("Detail conditions must contain one valid split")
    if split is not None and set(conditions["split"]) != {split}:
        raise ValueError("Detail conditions do not match requested split")
    if not conditions["condition"].map(lambda value: bool(_CONDITION.fullmatch(value))).all():
        raise ValueError("Unknown detail condition label")
    if conditions.duplicated(["speaker_name", "identity_id", "detail_id", "condition"]).any():
        raise ValueError("Duplicate detail condition role")
    if conditions.groupby("text_id")["text"].nunique().max() != 1:
        raise ValueError("One text_id maps to different texts")
    if conditions.groupby("text_id")["detail"].nunique().max() != 1:
        raise ValueError("One text maps to different detail spans")
    if any(row.detail and not row.text.endswith(row.detail) for row in conditions.itertuples()):
        raise ValueError("A detail span is not the exact suffix of its input text")
    allowed_status = {"approved", "silver_exploratory", "unreviewed", "control"}
    if not set(conditions["review_status"]) <= allowed_status:
        raise ValueError("Unknown detail review_status")
    if (conditions.loc[conditions["speaker_name"] == "", "review_status"] != "control").any():
        raise ValueError("Shared control rows must be marked control")
    if (conditions.loc[conditions["speaker_name"] != "", "review_status"] == "control").any():
        raise ValueError("Narrator rows cannot be marked as shared controls")
    if not conditions["group_id"].str.strip().ne("").all():
        raise ValueError("Detail condition group_id cannot be empty")
    baselines = conditions[conditions.condition == "I"]
    identities = {(row.speaker_name, row.identity_id): row.text for row in baselines.itertuples()}
    for row in baselines.itertuples():
        if not row.speaker_name or row.identity_id != text_id(row.text) or row.detail_id or row.detail:
            raise ValueError("Identity IDs must match their exact baseline text")
    cases = conditions[conditions.condition == "IA"]
    if cases.empty:
        raise ValueError("Detail conditions need at least one IA case")
    details = {}
    for row in cases.itertuples():
        identity = identities.get((row.speaker_name, row.identity_id))
        if identity is None or not row.detail or row.text != identity + "\n\n" + row.detail:
            raise ValueError("IA must contain its exact narrator identity and detail")
        if row.detail_id != stable_id(row.speaker_name, identity, row.detail):
            raise ValueError("Detail IDs must match narrator, identity and exact detail")
        details[(row.speaker_name, row.detail_id)] = row.detail
    for row in conditions.itertuples():
        if row.condition == "A0" or re.fullmatch(r"N[1-9][0-9]*A", row.condition):
            if row.identity_id or details.get((row.speaker_name, row.detail_id)) != row.detail:
                raise ValueError("Detail-only controls must reference an exact IA detail")
        elif re.fullmatch(r"IF[1-9][0-9]*", row.condition):
            identity = identities.get((row.speaker_name, row.identity_id))
            if identity is None or row.detail_id or not row.detail or row.text != identity + "\n\n" + row.detail:
                raise ValueError("IF must contain its exact narrator identity and filler")
        elif row.condition not in {"I", "IA"}:
            if row.speaker_name or row.identity_id or row.detail_id or row.review_status != "control":
                raise ValueError("Neutral and filler controls must have empty narrator IDs")


def build_detail_inputs(pairs, notes, splits, *, split="dev", review=None,
                       limit=None, speaker=None, detail_ids=None):
    """Build reviewed single-detail cases and all their neutral/filler controls.

Returns conditions, unique texts, selected details, exclusions, and a manifest.
Gold requires explicit include/true reviews. Silver uses the same eligibility
decision but remains labelled machine-selected and exploratory, never approved.
The optional limit is applied to a stable speaker/detail-ID order before scores.
"""
    if split not in {"dev", "heldout", "silver"}:
        raise ValueError("split must be dev, heldout or silver")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("limit must be a positive integer")
    required = {"speaker_name", "reduced_text", "removed_detail", "full_text", "identity_text_type",
                "detail_text_type", "comparison_scope", "detail_cluster"}
    if not required <= set(pairs) or not {"speaker_name", "note_text"} <= set(notes) \
            or not {"speaker_name", "split"} <= set(splits):
        raise ValueError("Pairs, notes and splits are missing source columns")
    if splits["speaker_name"].duplicated().any() or not set(pairs["speaker_name"]) <= set(splits["speaker_name"]):
        raise ValueError("Every speaker needs exactly one recorded split")
    if pairs[list(required)].isna().any().any() or not all(
            pairs[column].map(lambda value: isinstance(value, str)).all() for column in required):
        raise ValueError("Source pair fields must contain exact nonmissing strings")
    reviews = _review_map(review)
    known_ids = {stable_id(row.speaker_name, row.reduced_text, row.removed_detail) for row in pairs.itertuples()}
    selected_speakers = set(splits.loc[splits["split"] == split, "speaker_name"])
    if speaker is not None and speaker not in selected_speakers:
        raise ValueError("Requested speaker is not in this split")
    source = pairs.copy(deep=True)
    if "sheet_row" not in source:
        source["sheet_row"] = source.index + 2
    source = source[source["speaker_name"].isin(selected_speakers)]
    experimental = select_experimental_pairs(source)
    excluded, eligible = [], []

    def exclude(who, identity, did, rows, reason):
        excluded.append(dict(speaker_name=who, identity_id=text_id(identity), detail_id=did,
                             sheet_rows=rows, reason=reason))

    for row in source.loc[~source.index.isin(experimental.index)].itertuples():
        exclude(row.speaker_name, row.reduced_text, stable_id(row.speaker_name, row.reduced_text, row.removed_detail),
                str(row.sheet_row), "not_experimental")
    note_lookup = {}
    for position, row in notes.iterrows():
        note_lookup.setdefault((row.speaker_name, row.note_text), []).append(int(position) + 2)
    grouped = experimental.groupby(["speaker_name", "reduced_text", "removed_detail"], sort=False, dropna=False)
    for (who, identity, detail), rows in grouped:
        did = stable_id(who, identity, detail)
        sheet_rows = ";".join(str(value) for value in sorted(rows.sheet_row))
        decision, preserves = reviews.get(did, ("pending", ""))
        reason = None
        if not identity.strip() or not detail.strip():
            reason = "empty_baseline_or_detail"
        elif any(row.full_text != identity + "\n\n" + detail for row in rows.itertuples()):
            reason = "assembly_mismatch"
        elif "\n\n" in detail:
            reason = "multi_note_block"
        elif (who, detail) not in note_lookup:
            reason = "not_exact_single_source_note"
        elif any(rows[column].nunique() != 1 for column in
                 ("identity_text_type", "detail_text_type", "comparison_scope")):
            reason = "inconsistent_duplicate_metadata"
        elif decision == "exclude" or preserves == "false":
            reason = "review_excluded"
        elif decision != "include":
            reason = "review_pending"
        if reason is not None:
            exclude(who, identity, did, sheet_rows, reason)
            continue
        eligible.append(dict(detail_id=did, speaker_name=who, split=split, identity_id=text_id(identity),
            identity_text=identity, detail_text=detail, identity_text_type=rows.iloc[0].identity_text_type,
            detail_text_type=rows.iloc[0].detail_text_type, comparison_scope=rows.iloc[0].comparison_scope,
            detail_cluster="; ".join(sorted(set(rows.detail_cluster))), sheet_rows=sheet_rows,
            source_note_rows=";".join(map(str, note_lookup[(who, detail)])), decision=decision,
            preserves_identity_meaning=preserves,
            review_status="silver_exploratory" if split == "silver" else "approved"))
    n_eligible = len(eligible)
    eligible.sort(key=lambda row: (row["speaker_name"], row["detail_id"]))
    requested_ids = set(detail_ids or [])
    if requested_ids - {row["detail_id"] for row in eligible}:
        raise ValueError("Requested detail IDs are not eligible in this split")
    selected = []
    for row in eligible:
        if speaker is not None and row["speaker_name"] != speaker:
            reason = "speaker_selection"
        elif requested_ids and row["detail_id"] not in requested_ids:
            reason = "detail_selection"
        elif limit is not None and len(selected) >= limit:
            reason = "limit_selection"
        else:
            selected.append(row)
            continue
        exclude(row["speaker_name"], row["identity_text"], row["detail_id"], row["sheet_rows"], reason)
    details = pd.DataFrame(selected, columns=DETAIL_COLUMNS)
    for _, group in details.groupby(["speaker_name", "identity_id"]):
        if any(group[column].nunique() != 1 for column in ("identity_text_type", "comparison_scope")):
            raise ValueError("Same narrator and identity have conflicting source metadata")
    rows = []

    def add(group, who, condition, did, iid, text, detail, status):
        rows.append(dict(group_id=group, speaker_name=who, split=split, condition=condition,
                         text_id=text_id(text), text=text, detail_id=did, identity_id=iid,
                         detail=detail, review_status=status))

    for row in selected:
        who, did, iid = row["speaker_name"], row["detail_id"], row["identity_id"]
        identity, detail, status = row["identity_text"], row["detail_text"], row["review_status"]
        group = f"det_{did}"
        add(group, who, "A0", did, "", detail, detail, status)
        for k, neutral in enumerate(NEUTRAL_PREFIXES, 1):
            add(group, who, f"N{k}A", did, "", neutral + "\n\n" + detail, detail, status)
        add(f"ia_{did}", who, "IA", did, iid, identity + "\n\n" + detail, detail, status)
    for row in details.drop_duplicates(["speaker_name", "identity_id"]).to_dict("records"):
        who, iid, identity, status = row["speaker_name"], row["identity_id"], row["identity_text"], row["review_status"]
        group = "id_" + stable_id(who, identity)
        add(group, who, "I", "", iid, identity, "", status)
        for j, filler in enumerate(FILLERS, 1):
            add(group, who, f"IF{j}", "", iid, identity + "\n\n" + filler, filler, status)
    if selected:
        for k, neutral in enumerate(NEUTRAL_PREFIXES, 1):
            add(f"neutral_{k}", "", f"N{k}", "", "", neutral, neutral, "control")
            for j, filler in enumerate(FILLERS, 1):
                add(f"neutral_{k}", "", f"N{k}F{j}", "", "", neutral + "\n\n" + filler, filler, "control")
        for j, filler in enumerate(FILLERS, 1):
            add(f"filler_{j}", "", f"F{j}", "", "", filler, filler, "control")
    conditions = pd.DataFrame(rows, columns=CONDITION_COLUMNS)
    texts = conditions[["text_id", "text"]].drop_duplicates().reset_index(drop=True)
    if not conditions.empty:
        validate_detail_conditions(conditions, split)
    manifest = dict(schema_version=1, experiment="detail_decomposition", split=split,
        n_source_pairs=len(source), n_eligible_details_before_selection=n_eligible, n_selected_details=len(details),
        n_speakers=int(details["speaker_name"].nunique()), n_conditions=len(conditions), n_unique_texts=len(texts),
        selection=dict(limit=limit, speaker=speaker, detail_ids=sorted(requested_ids),
                       order="speaker_name, detail_id; independent of model scores"),
        neutral_prefixes=list(NEUTRAL_PREFIXES), fillers=list(FILLERS),
        review_source="automated eligibility; exploratory" if split == "silver" else "supplied eligibility review table",
        unknown_review_ids=sorted(set(reviews) - known_ids),
        limitations=["Eligibility is inherited from the supplied review decisions, not established by this script.",
                     "Every selected detail is a complete exact source note; no second detail or Experiment 2 pair is required.",
                     "Control sentences are fixed comparisons, not a guarantee of effects shared by every added sentence.",
                     "Silver is machine-selected and exploratory even when its eligibility decision says include."])
    return conditions, texts, details, pd.DataFrame(excluded, columns=EXCLUSION_COLUMNS), manifest

"""Loads and validates the reviewed calibration statements for the manhood and womanhood axes.

This is the data step of Experiment 1 (representation comparison: manhood and womanhood
measurements fitted on calibration statements). The labels describe communicated meaning, not a
person's actual identity or a numerical intensity, and an unspecified relation is not an excluded one.
It reads data/calibration/identity_axes_draft.csv and speaker description tables, and returns
checked tables.

Names:
    AXIS_CALIBRATION: path of the calibration CSV.
    AXIS_RELATIONS: allowed relation values for one axis.
    AXIS_TARGETS: the seven target classes a statement can have.
    AXIS_COLUMNS: required columns of the calibration CSV.
    AXIS_ANNOTATION_COLUMNS: columns filled in by the annotator.
    SOURCE_ANNOTATION_COLUMNS: columns of the per-speaker review table.
    RELATIONS_BY_TARGET: the (manhood, womanhood) relations each target requires.
"""
from pathlib import Path

import pandas as pd

from averagemeout.data import ROOT, read_csv_exact, text_id

AXIS_CALIBRATION = ROOT / "data" / "calibration" / "identity_axes_draft.csv"
AXIS_RELATIONS = ("affirmed", "excluded", "unspecified", "unclear")
AXIS_TARGETS = (
    "man_only", "woman_only", "both", "genderless", "other_gender",
    "nonbinary_unspecified", "unspecified",
)
AXIS_COLUMNS = (
    "text_id", "text", "family", "split", "target", "manhood_relation",
    "womanhood_relation", "manhood_evidence", "womanhood_evidence",
    "review_status", "source",
)
AXIS_ANNOTATION_COLUMNS = (
    "manhood_relation", "manhood_evidence",
    "womanhood_relation", "womanhood_evidence",
)
SOURCE_ANNOTATION_COLUMNS = (
    "speaker_name", "text", "text_type", "identity_terms",
    "text_id",
)
RELATIONS_BY_TARGET = {
    "man_only": ("affirmed", "excluded"),
    "woman_only": ("excluded", "affirmed"),
    "both": ("affirmed", "affirmed"),
    "genderless": ("excluded", "excluded"),
    "other_gender": ("excluded", "excluded"),
    "nonbinary_unspecified": ("unspecified", "unspecified"),
    "unspecified": ("unspecified", "unspecified"),
}


def _check_exact_texts(frame, allow_shared=False):
    """Takes:
        frame: table with text and text_id columns.
        allow_shared: when True, different rows may share the same text.
    Returns:
        Nothing.
    Purpose:
        Checks that every row has nonempty exact text whose text_id is the hash of that text.
    Errors:
        ValueError when the table is empty, a text is blank, a text_id does not match, or texts repeat; stops the run.
    Variables:
        x: one cell value.
    """
    if frame.empty:
        raise ValueError("No calibration/annotation rows")
    if not frame["text"].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError("Every row needs nonempty exact text")
    if not frame["text_id"].eq(frame["text"].map(text_id)).all():
        raise ValueError("text_id must hash the exact text; do not silently normalize wording")
    if not allow_shared and (frame["text"].duplicated().any() or frame["text_id"].duplicated().any()):
        raise ValueError("Duplicate exact texts or text IDs")


def source_identity_rows(pairs):
    """Takes:
        pairs: table with speaker_name, reduced_text and identity_text_type columns.
    Returns:
        Table with one blank review row per speaker, using SOURCE_ANNOTATION_COLUMNS.
    Purpose:
        Makes one review row per speaker and keeps the exact source text of their first baseline.
        Baselines that differ only in whitespace are merged; materially different ones are refused.
    Errors:
        ValueError when columns are missing, the table is empty, a value is blank, baselines differ in wording
        or text type; stops the run.
    Variables:
        required: column names that must exist.
        missing: required columns that are absent.
        column: column being checked.
        records: output rows.
        speaker: speaker name.
        group: rows of that speaker.
        first: first row of that speaker.
        record: the output row being built.
        x: one cell value.
    """
    required = {"speaker_name", "reduced_text", "identity_text_type"}
    missing = required - set(pairs.columns)
    if missing:
        raise ValueError(f"Missing source identity columns: {sorted(missing)}")
    if pairs.empty:
        raise ValueError("No source identity rows")
    for column in required:
        if not pairs[column].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
            raise ValueError(f"Every source row needs nonempty {column}")
    records = []
    for speaker, group in pairs.groupby("speaker_name", sort=False):
        if group["reduced_text"].map(lambda x: " ".join(x.split())).nunique() != 1:
            raise ValueError(f"Different identity baselines for {speaker}; cannot collapse their meanings")
        if group["identity_text_type"].nunique() != 1:
            raise ValueError(f"Inconsistent identity text types for {speaker}")
        first = group.iloc[0]
        record = dict.fromkeys(SOURCE_ANNOTATION_COLUMNS, "")
        record.update(
            speaker_name=speaker, text=first["reduced_text"],
            text_type=first["identity_text_type"],
            text_id=text_id(first["reduced_text"]),
        )
        records.append(record)
    return pd.DataFrame(records, columns=SOURCE_ANNOTATION_COLUMNS)


def _check_review_status(frame, require_reviewed):
    """Takes:
        frame: table with a review_status column.
        require_reviewed: when True, every non-excluded row must be approved.
    Returns:
        Nothing.
    Purpose:
        Checks that review_status values are valid and, if asked, that no active row is still pending.
    Errors:
        ValueError for an unknown status; PermissionError when unreviewed active rows remain. Both stop the run.
    Variables:
        active: rows not marked excluded.
    """
    if not frame["review_status"].isin(("pending", "approved", "excluded")).all():
        raise ValueError("review_status must be pending, approved, or excluded")
    active = frame[frame["review_status"] != "excluded"]
    if require_reviewed and not active["review_status"].eq("approved").all():
        raise PermissionError("Unreviewed annotations remain; review each active row before use")


def validate_source_annotations(frame):
    """Takes:
        frame: speaker description table with SOURCE_ANNOTATION_COLUMNS.
    Returns:
        A copy of the table.
    Purpose:
        Validates speaker descriptions without assigning axes or requiring a review status.
        Speakers may share the same wording and text ID, but each speaker has one row.
    Errors:
        ValueError for missing columns, a blank or repeated speaker_name, or bad texts; stops the run.
    Variables:
        missing: required columns that are absent.
        x: one cell value.
    """
    missing = set(SOURCE_ANNOTATION_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing source annotation columns: {sorted(missing)}")
    if not frame["speaker_name"].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError("Every source annotation needs a speaker_name")
    if frame["speaker_name"].duplicated().any():
        raise ValueError("Only one annotation row per speaker_name is allowed")
    _check_exact_texts(frame, allow_shared=True)
    return frame.copy()


def validate_axis_annotations(frame, require_reviewed=False):
    """Takes:
        frame: calibration table with text, review_status and the axis annotation columns.
        require_reviewed: when True, every active row must be approved.
    Returns:
        A copy of the table.
    Purpose:
        Validates the axis labels and their supporting evidence. Pending rows may be blank; approved rows need both
        relations and quoted evidence unless the relation is unspecified. Excluded rows are kept as a review record.
    Errors:
        ValueError for missing columns, bad relation values, evidence that is not a substring of the text,
        or incomplete approved rows; PermissionError from the review check. Each stops the run.
    Variables:
        required: column names that must exist.
        missing: required columns that are absent.
        axis: "manhood" or "womanhood".
        relations: relation column of that axis.
        row: one row as a dict.
        evidence: supporting wording of that row for that axis.
    """
    required = {"text_id", "text", "review_status", *AXIS_ANNOTATION_COLUMNS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing annotation columns: {sorted(missing)}")
    _check_exact_texts(frame)
    _check_review_status(frame, require_reviewed=False)
    for axis in ("manhood", "womanhood"):
        relations = frame[f"{axis}_relation"]
        if not relations.isin((*AXIS_RELATIONS, "")).all():
            raise ValueError(f"Invalid {axis}_relation")
        for row in frame.to_dict("records"):
            evidence = row[f"{axis}_evidence"]
            if evidence and evidence not in row["text"]:
                raise ValueError(f"{axis}_evidence must be a literal substring: {row['text_id']}")
            if row["review_status"] == "approved":
                if not row[f"{axis}_relation"]:
                    raise ValueError("Approved annotations require both axis relations")
                if row[f"{axis}_relation"] != "unspecified" and not evidence:
                    raise ValueError("Approved affirmed/excluded/unclear relations need supporting wording")
    _check_review_status(frame, require_reviewed)
    return frame.copy()


def load_axis_calibration(path=AXIS_CALIBRATION, require_reviewed=True):
    """Takes:
        path: calibration CSV to read.
        require_reviewed: when True (default), refuse while active rows are still pending.
    Returns:
        Table of active (not excluded) rows with a fresh index.
    Purpose:
        Loads exact text and validates the calibration. Every split must keep all seven targets and both
        affirmed and excluded examples for each axis. Use False only for drafts and CPU tests, not for research readouts.
    Errors:
        ValueError for missing columns, bad split, target, relation, family or source, families that cross splits,
        target and relation mismatches, or missing coverage; PermissionError from the review check. Each stops the run.
    Variables:
        frame: raw calibration table.
        missing: required columns that are absent.
        axis: "manhood" or "womanhood".
        active: rows not marked excluded.
        row: one row as a dict.
        actual: the row's (manhood, womanhood) relations.
        split: split name.
        part: active rows of that split.
        missing_targets: targets absent from that split.
    """
    frame = read_csv_exact(Path(path))
    missing = set(AXIS_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing axis calibration columns: {sorted(missing)}")
    _check_exact_texts(frame)
    if not frame["split"].isin(("train", "val", "test")).all():
        raise ValueError("split must be train, val, or test")
    if not frame["target"].isin(AXIS_TARGETS).all():
        raise ValueError("Invalid axis calibration target")
    if not frame["family"].str.strip().ne("").all() or not frame["source"].str.strip().ne("").all():
        raise ValueError("Every calibration row needs a family and source")
    if frame.groupby("family")["split"].nunique().gt(1).any():
        raise ValueError("Calibration wording families must not cross splits")
    for axis in ("manhood", "womanhood"):
        if not frame[f"{axis}_relation"].isin(AXIS_RELATIONS).all():
            raise ValueError(f"Invalid {axis}_relation")
    # Reuse evidence/status checks without modifying or supplementing the text.
    validate_axis_annotations(frame, require_reviewed=require_reviewed)
    active = frame.loc[frame["review_status"] != "excluded"].copy()
    for row in active.to_dict("records"):
        actual = (row["manhood_relation"], row["womanhood_relation"])
        if actual != RELATIONS_BY_TARGET[row["target"]]:
            raise ValueError(f"Target/axis relation mismatch for {row['text_id']}; unspecified is not excluded")
        for axis in ("manhood", "womanhood"):
            if row[f"{axis}_relation"] != "unspecified" and not row[f"{axis}_evidence"]:
                raise ValueError(f"Known {axis} relation needs supporting wording")
    for split in ("train", "val", "test"):
        part = active.loc[active["split"] == split]
        missing_targets = set(AXIS_TARGETS) - set(part["target"])
        if missing_targets:
            raise ValueError(f"{split} lacks target coverage after exclusions: {sorted(missing_targets)}")
        for axis in ("manhood", "womanhood"):
            if not {"affirmed", "excluded"} <= set(part[f"{axis}_relation"]):
                raise ValueError(f"{split} needs affirmed and excluded {axis} examples")
    return active.reset_index(drop=True)

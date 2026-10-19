"""Validated, separately reviewed calibration for the proposed identity axes.

These labels describe communicated meaning, not a person's actual identity or a
numerical intensity. An unspecified relation is not an excluded relation.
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
    "review_status", "reviewer", "source",
)
ANNOTATION_COLUMNS = (
    "manhood_relation", "womanhood_relation", "manhood_evidence",
    "womanhood_evidence", "other_communicated_meaning", "reviewer",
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


def _check_exact_texts(frame):
    if frame.empty:
        raise ValueError("No calibration/annotation rows")
    if not frame["text"].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError("Every row needs nonempty exact text")
    if not frame["text_id"].eq(frame["text"].map(text_id)).all():
        raise ValueError("text_id must hash the exact text; do not silently normalize wording")
    if frame["text"].duplicated().any() or frame["text_id"].duplicated().any():
        raise ValueError("Duplicate exact texts or text IDs")


def validate_axis_annotations(frame, require_reviewed=False):
    """Validate text-meaning annotations; return a copy without inferring labels.

    Pending rows may have blank axis cells. An approved row requires a reviewer,
    both relations, and literal supporting evidence for affirmed/excluded/unclear
    relations. Evidence for unspecified relations may be blank. Excluded rows are
    retained here so the review record is not lost.
    """
    required = {"text_id", "text", "review_status", *ANNOTATION_COLUMNS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing annotation columns: {sorted(missing)}")
    _check_exact_texts(frame)
    if not frame["review_status"].isin(("pending", "approved", "excluded")).all():
        raise ValueError("review_status must be pending, approved, or excluded")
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
    approved = frame[frame["review_status"] == "approved"]
    if not approved["reviewer"].map(lambda x: bool(str(x).strip())).all():
        raise ValueError("Approved annotations require a reviewer")
    active = frame[frame["review_status"] != "excluded"]
    if require_reviewed and not active["review_status"].eq("approved").all():
        raise PermissionError("Unreviewed annotations remain; review each active row before use")
    return frame.copy()


def load_axis_calibration(path=AXIS_CALIBRATION, require_reviewed=True):
    """Load exact text and validate the axis instrument's separate calibration.

    Default use is blocked while active rows are pending. Explicitly excluded
    review rows are removed, then every split must retain all seven targets and
    both known relation values for each axis. ``require_reviewed=False`` is for
    preparing/reviewing drafts and CPU tests, not training research readouts.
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
    annotation = frame.assign(other_communicated_meaning="")
    validate_axis_annotations(annotation, require_reviewed=require_reviewed)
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

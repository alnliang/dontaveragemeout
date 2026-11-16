"""Center an optional identity-axis display on reviewed training genderless examples.

This changes only the plotted origin. It preserves the raw manhood/womanhood
logits, their differences, and the original classifier boundaries. It does not
fit a model, infer anyone's identity, rescale coordinates, or clip negative values.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


RAW_COLUMNS = ("axis_manhood_logit", "axis_womanhood_logit")
DISPLAY_COLUMNS = ("display_x_womanhood", "display_y_manhood")
CALIBRATION_COLUMNS = (
    "text_id", "split", "target", "manhood_relation", "womanhood_relation",
    "review_status",
)


def _check_ids(frame: pd.DataFrame, label: str) -> None:
    """Require unique, nonempty string IDs without changing their exact values."""
    ids = frame["text_id"]
    if not ids.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError(f"{label} text_id values must be nonempty strings")
    if ids.duplicated().any():
        raise ValueError(f"{label} text_id values must be unique")


def center_on_genderless_training(
    calibration: pd.DataFrame, scores: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Return display coordinates and their train-only reference provenance.

    Match the two input tables one-to-one by exact ``text_id``, retaining the
    calibration row order, index and metadata. The reference is the mean raw
    logit pair of ``split=train, target=genderless`` rows. Every such row must
    be approved and explicitly exclude both manhood and womanhood. Validation,
    test, other-gender and unspecified examples never define the origin.

    The returned x coordinate is the womanhood logit minus its reference mean;
    y is the manhood logit minus its reference mean. Raw logits remain available.
    The original zero-logit classification boundaries move to the negative
    reference means; they do not move to the new origin.
    """
    for label, frame, required in (
        ("Calibration", calibration, CALIBRATION_COLUMNS),
        ("Scores", scores, ("text_id", *RAW_COLUMNS)),
    ):
        if not isinstance(frame, pd.DataFrame):
            raise ValueError(f"{label} must be a DataFrame")
        if frame.columns.duplicated().any():
            raise ValueError(f"{label} column names must be unique")
        missing = set(required) - set(frame.columns)
        if missing:
            raise ValueError(f"{label} is missing required columns: {sorted(missing)}")
        _check_ids(frame, label)

    if set(calibration["text_id"]) != set(scores["text_id"]):
        raise ValueError("Calibration and scores must contain exactly the same text_id values")
    if set((*RAW_COLUMNS, *DISPLAY_COLUMNS)) & set(calibration.columns):
        raise ValueError("Calibration already contains generated score or display columns")

    aligned = scores.set_index("text_id").loc[calibration["text_id"], list(RAW_COLUMNS)]
    try:
        raw = aligned.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Axis logits must be finite numeric values") from exc
    if not np.isfinite(raw).all():
        raise ValueError("Axis logits must be finite numeric values")

    anchor_mask = (
        calibration["split"].eq("train") & calibration["target"].eq("genderless")
    ).to_numpy()
    if not anchor_mask.any():
        raise ValueError("No training genderless reference rows are available")
    anchors = calibration.loc[anchor_mask]
    if not anchors["review_status"].eq("approved").all():
        raise ValueError("Training genderless reference rows must all be approved")
    if not anchors[["manhood_relation", "womanhood_relation"]].eq("excluded").all().all():
        raise ValueError("Training genderless reference rows must explicitly exclude both axes")

    with np.errstate(over="ignore", invalid="ignore"):
        means = raw[anchor_mask].mean(axis=0)
        centered = raw - means
    if not np.isfinite(means).all() or not np.isfinite(centered).all():
        raise ValueError("Reference means and display coordinates must remain finite")

    coordinates = calibration.copy(deep=True)
    for i, column in enumerate(RAW_COLUMNS):
        coordinates[column] = raw[:, i]
    coordinates["display_x_womanhood"] = centered[:, 1]
    coordinates["display_y_manhood"] = centered[:, 0]

    reference = {
        "schema_version": 1,
        "method": "training_genderless_mean_translation",
        "reference_split": "train",
        "reference_target": "genderless",
        "reference_count": int(anchor_mask.sum()),
        "reference_text_ids": anchors["text_id"].tolist(),
        "raw_mean": {column: float(means[i]) for i, column in enumerate(RAW_COLUMNS)},
        "display_axes": {"x": "display_x_womanhood", "y": "display_y_manhood"},
        "translated_classifier_boundaries": {
            "display_x_womanhood": float(-means[1]),
            "display_y_manhood": float(-means[0]),
        },
        "interpretation": (
            "Display only; no new classifier. The origin is the reviewed training "
            "genderless/agender reference mean by construction, not an identity assignment. "
            "Held-out genderless examples need not lie at the origin. Other-gender and "
            "unspecified examples may overlap this reference. Raw logits and their "
            "differences are preserved; no scaling or clipping is applied."
        ),
    }
    return coordinates, reference

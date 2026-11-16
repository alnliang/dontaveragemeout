"""Check that the optional origin change uses training references and preserves measurements."""
import json

import numpy as np
import pandas as pd
import pytest

from averagemeout.exp1_axis_display import center_on_genderless_training


@pytest.fixture
def inputs():
    rows = [
        ("train_a", "train", "genderless", "excluded", "excluded"),
        ("train_b", "train", "genderless", "excluded", "excluded"),
        ("val_a", "val", "genderless", "excluded", "excluded"),
        ("test_a", "test", "genderless", "excluded", "excluded"),
        ("other", "train", "other_gender", "excluded", "excluded"),
        ("unknown", "train", "unspecified", "unspecified", "unspecified"),
        ("both", "train", "both", "affirmed", "affirmed"),
    ]
    calibration = pd.DataFrame(rows, columns=(
        "text_id", "split", "target", "manhood_relation", "womanhood_relation",
    ))
    calibration["review_status"] = "approved"
    calibration["text"] = [f"Exact statement {number}" for number in range(len(rows))]
    calibration.index = [11, 15, 21, 23, 28, 33, 47]
    scores = pd.DataFrame({
        "text_id": calibration["text_id"].tolist(),
        "axis_manhood_logit": [-4., -2., 10., 20., 30., 40., 0.],
        "axis_womanhood_logit": [-8., -4., 16., 24., 32., 40., 0.],
    })
    return calibration, scores


def test_reference_uses_only_reviewed_training_genderless_rows(inputs):
    calibration, scores = inputs
    coordinates, reference = center_on_genderless_training(calibration, scores)
    assert reference["reference_count"] == 2
    assert reference["reference_text_ids"] == ["train_a", "train_b"]
    assert reference["raw_mean"] == {"axis_manhood_logit": -3., "axis_womanhood_logit": -6.}
    anchor = coordinates[coordinates.text_id.isin(reference["reference_text_ids"])]
    np.testing.assert_array_equal(anchor[["display_x_womanhood", "display_y_manhood"]].mean(), [0., 0.])
    changed = scores.copy()
    changed.loc[~changed.text_id.isin(["train_a", "train_b"]), ["axis_manhood_logit", "axis_womanhood_logit"]] *= 100
    _, changed_reference = center_on_genderless_training(calibration, changed)
    assert changed_reference == reference
    json.dumps(reference, allow_nan=False)


def test_aligns_exact_ids_preserves_metadata_order_and_inputs(inputs):
    calibration, scores = inputs
    original_calibration, original_scores = calibration.copy(deep=True), scores.copy(deep=True)
    coordinates, _ = center_on_genderless_training(calibration, scores.iloc[::-1])
    pd.testing.assert_frame_equal(coordinates[calibration.columns], calibration)
    np.testing.assert_array_equal(coordinates.axis_manhood_logit, scores.axis_manhood_logit)
    np.testing.assert_array_equal(coordinates.axis_womanhood_logit, scores.axis_womanhood_logit)
    pd.testing.assert_frame_equal(calibration, original_calibration)
    pd.testing.assert_frame_equal(scores, original_scores)


def test_translation_preserves_differences_and_moves_original_boundaries(inputs):
    calibration, scores = inputs
    coordinates, reference = center_on_genderless_training(calibration, scores)
    for raw, display in (("axis_manhood_logit", "display_y_manhood"),
                         ("axis_womanhood_logit", "display_x_womanhood")):
        raw_values, display_values = coordinates[raw].to_numpy(), coordinates[display].to_numpy()
        np.testing.assert_array_equal(
            raw_values[:, None] - raw_values[None, :],
            display_values[:, None] - display_values[None, :],
        )
        boundary = reference["translated_classifier_boundaries"][display]
        np.testing.assert_array_equal(raw_values > 0, display_values > boundary)
    assert reference["translated_classifier_boundaries"] == {
        "display_x_womanhood": 6., "display_y_manhood": 3.,
    }
    # Only the mean is centered: individual references and held-out rows keep their spread.
    assert coordinates.loc[11, "display_x_womanhood"] == -2.
    assert coordinates.loc[15, "display_x_womanhood"] == 2.
    assert coordinates.loc[23, "display_x_womanhood"] == 30.


@pytest.mark.parametrize("table", ["calibration", "scores"])
def test_rejects_duplicate_or_invalid_ids(inputs, table):
    calibration, scores = inputs
    frame = calibration if table == "calibration" else scores
    frame.loc[frame.index[1], "text_id"] = frame.iloc[0].text_id
    with pytest.raises(ValueError, match="unique"):
        center_on_genderless_training(calibration, scores)
    frame.loc[frame.index[1], "text_id"] = " "
    with pytest.raises(ValueError, match="nonempty strings"):
        center_on_genderless_training(calibration, scores)


@pytest.mark.parametrize("change", ["missing", "extra", "different"])
def test_rejects_nonmatching_score_id_sets(inputs, change):
    calibration, scores = inputs
    if change == "missing":
        scores = scores.iloc[:-1]
    elif change == "extra":
        scores = pd.concat([scores, pd.DataFrame([dict(scores.iloc[0], text_id="extra")])])
    else:
        scores.loc[0, "text_id"] = "changed"
    with pytest.raises(ValueError, match="exactly the same"):
        center_on_genderless_training(calibration, scores)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf, "not numeric"])
def test_rejects_nonfinite_or_nonnumeric_scores(inputs, bad_value):
    calibration, scores = inputs
    scores["axis_manhood_logit"] = scores["axis_manhood_logit"].astype(object)
    scores.loc[4, "axis_manhood_logit"] = bad_value
    with pytest.raises(ValueError, match="finite numeric"):
        center_on_genderless_training(calibration, scores)


def test_requires_training_genderless_anchors(inputs):
    calibration, scores = inputs
    calibration.loc[calibration["split"] == "train", "target"] = "other_gender"
    with pytest.raises(ValueError, match="No training genderless"):
        center_on_genderless_training(calibration, scores)


@pytest.mark.parametrize("column,value,match", [
    ("review_status", "pending", "approved"),
    ("review_status", "excluded", "approved"),
    ("manhood_relation", "unspecified", "explicitly exclude"),
    ("womanhood_relation", "affirmed", "explicitly exclude"),
])
def test_requires_approved_explicit_exclusion_anchors(inputs, column, value, match):
    calibration, scores = inputs
    calibration.loc[11, column] = value
    with pytest.raises(ValueError, match=match):
        center_on_genderless_training(calibration, scores)


@pytest.mark.parametrize("table,column", [
    ("calibration", "review_status"), ("calibration", "manhood_relation"),
    ("scores", "axis_womanhood_logit"),
])
def test_requires_schema_columns(inputs, table, column):
    calibration, scores = inputs
    if table == "calibration":
        calibration = calibration.drop(columns=column)
    else:
        scores = scores.drop(columns=column)
    with pytest.raises(ValueError, match="missing required columns"):
        center_on_genderless_training(calibration, scores)


def test_rejects_duplicate_columns_and_existing_generated_columns(inputs):
    calibration, scores = inputs
    duplicate = pd.concat([scores, scores[["axis_manhood_logit"]]], axis=1)
    with pytest.raises(ValueError, match="column names must be unique"):
        center_on_genderless_training(calibration, duplicate)
    calibration["display_x_womanhood"] = 123
    with pytest.raises(ValueError, match="already contains generated"):
        center_on_genderless_training(calibration, scores)

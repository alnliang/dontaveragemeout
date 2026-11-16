"""This file checks the axis data loader in averagemeout/exp1_axis_data.py for Experiment 1 (representation comparison).
The loader reads the reviewed calibration statements for the manhood and womanhood axes and the source identity annotation tables, and checks them.
The tests check the counts and review status of the calibration file, and that bad review values, missing coverage, changed text, duplicates, family leakage and wrong labels are refused.
They also check that the source annotation rows keep the exact text of each speaker.
Edited copies of the files are written only inside temporary folders.
"""

import pandas as pd
import pytest

from averagemeout.exp1_axis_data import (
    AXIS_CALIBRATION, AXIS_RELATIONS, AXIS_TARGETS, SOURCE_ANNOTATION_COLUMNS,
    load_axis_calibration, source_identity_rows, validate_axis_annotations,
    validate_source_annotations,
)
from averagemeout.data import ROOT, load_pairs, read_csv_exact, text_id


def write(tmp_path, frame):
    """Takes:
        tmp_path: the temporary folder from pytest.
        frame: the table to save.
    Returns:
        The path of the saved CSV file.
    Purpose:
        Saves a changed copy of the calibration table so the loader can read it.
    Variables:
        path: the file to write.
    """
    path = tmp_path / 'axes.csv'
    frame.to_csv(path, index=False)
    return path


def approved():
    """Takes:
        Nothing.
    Returns:
        The calibration table with every review status set to approved.
    Purpose:
        Gives a clean starting table that each test can then damage.
    Variables:
        frame: the calibration table read exactly as written.
    """
    frame = read_csv_exact(AXIS_CALIBRATION)
    return frame.assign(review_status='approved')


def test_draft_coverage_and_no_invented_review():
    """Checks that the calibration file has the expected counts, one split per family, all seven targets, approved status and no invented reviewer."""
    frame = load_axis_calibration(require_reviewed=False)
    assert len(frame) == 84 and frame.family.nunique() == 12
    assert frame.groupby('split').size().to_dict() == {'test': 21, 'train': 42, 'val': 21}
    assert frame.groupby('family').split.nunique().eq(1).all()
    assert set(frame.target) == set(AXIS_TARGETS)
    assert frame.review_status.eq('approved').all()  # approved by the team on 2026-11-12
    assert 'reviewer' not in frame.columns
    assert frame.source.eq('assistant_drafted_calibration').all()
    for axis in ('manhood', 'womanhood'):
        assert frame[f'{axis}_relation'].isin(AXIS_RELATIONS).all()
    assert len(load_axis_calibration()) == 84


def test_review_approval_and_explicit_exclusion(tmp_path):
    """Checks that an excluded row is left out of the result and that a pending row raises PermissionError."""
    frame = approved()
    frame.loc[0, 'review_status'] = 'excluded'
    result = load_axis_calibration(write(tmp_path, frame))
    assert len(result) == 83 and result.text.tolist() == frame.text.tolist()[1:]
    assert 'reviewer' not in result.columns
    frame.loc[1, 'review_status'] = 'pending'
    with pytest.raises(PermissionError, match='Unreviewed'):
        load_axis_calibration(write(tmp_path, frame))


def test_missing_coverage_after_exclusions_rejected(tmp_path):
    """Checks that excluding rows so that a split loses a target raises ValueError about coverage."""
    frame = approved()
    frame.loc[(frame.split == 'test') & (frame.target == 'genderless'), 'review_status'] = 'excluded'
    with pytest.raises(ValueError, match='coverage'):
        load_axis_calibration(write(tmp_path, frame))


def test_text_hash_and_duplicate_guards(tmp_path):
    """Checks that a changed text or a duplicated row raises ValueError."""
    frame = approved()
    frame.loc[0, 'text'] += ' '
    with pytest.raises(ValueError, match='exact text'):
        load_axis_calibration(write(tmp_path, frame))
    frame = pd.concat([approved(), approved().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match='Duplicate'):
        load_axis_calibration(write(tmp_path, frame))


def test_family_leakage_rejected(tmp_path):
    """Checks that a family that crosses splits raises ValueError."""
    frame = approved()
    frame.loc[frame.index[-1], 'family'] = frame.loc[0, 'family']
    with pytest.raises(ValueError, match='cross splits'):
        load_axis_calibration(write(tmp_path, frame))


@pytest.mark.parametrize('column,value,match', [
    ('manhood_relation', 'male', 'Invalid'),
    ('target', 'cis_man', 'Invalid'),
    ('split', 'dev', 'split must'),
    ('review_status', 'done', 'review_status'),
    ('womanhood_evidence', 'not actually in the text', 'literal substring'),
])
def test_invalid_metadata_rejected(tmp_path, column, value, match):
    """Checks that an invalid relation, target, split, review status or evidence raises ValueError with the matching message."""
    frame = approved()
    frame.loc[0, column] = value
    with pytest.raises(ValueError, match=match):
        load_axis_calibration(write(tmp_path, frame))


def test_unspecified_cannot_be_relabelled_as_excluded(tmp_path):
    """Checks that a nonbinary-unspecified statement cannot be labelled excluded, and raises ValueError."""
    frame = approved()
    idx = frame.index[frame.target == 'nonbinary_unspecified'][0]
    frame.loc[idx, ['manhood_relation', 'womanhood_relation']] = ['excluded', 'excluded']
    frame.loc[idx, ['manhood_evidence', 'womanhood_evidence']] = frame.loc[idx, 'text']
    with pytest.raises(ValueError, match='unspecified is not excluded'):
        load_axis_calibration(write(tmp_path, frame))


def test_source_annotations_preserve_text_without_review_metadata():
    """Checks that the source annotation file has the expected columns and rows, keeps each speaker's exact text and has no review fields."""
    frame = read_csv_exact(ROOT / 'data/annotations/identity_meanings_template.csv')
    assert list(frame.columns) == list(SOURCE_ANNOTATION_COLUMNS)
    assert len(frame) == 17 and frame.speaker_name.nunique() == 17
    assert frame.text_id.eq(frame.text.map(text_id)).all()
    assert 'review_status' not in frame.columns
    assert 'reviewer' not in frame.columns
    assert frame.identity_terms.ne('').all()
    expected = source_identity_rows(load_pairs())
    for column in ('speaker_name', 'text', 'text_type', 'text_id'):
        assert frame[column].tolist() == expected[column].tolist()
    # Ash's authorized exact Sheet1 addition belongs in the input itself.
    ash = frame.loc[frame.speaker_name.eq('Ash')].iloc[0]
    assert 'I "mostly identif[y] as a masculine person"' in ash.text
    assert ash.text_type == 'Mixed'
    validate_source_annotations(frame)


def test_source_identity_rows_preserve_variants_and_reject_different_meanings():
    """Checks that the source identity rows keep the spacing variants of a speaker's text, leave the input unchanged, and refuse two different meanings for one speaker."""
    pairs = load_pairs()
    before = pairs.copy(deep=True)
    rows = source_identity_rows(pairs)
    assert rows.speaker_name.nunique() == len(rows) == 17
    amaree_inputs = pairs.loc[pairs.speaker_name.eq('Amaree Jael'), 'reduced_text']
    assert amaree_inputs.nunique() == 2
    assert amaree_inputs.map(lambda x: ' '.join(x.split())).nunique() == 1
    amaree_row = rows.loc[rows.speaker_name.eq('Amaree Jael')].iloc[0]
    assert amaree_row.text == amaree_inputs.iloc[0]
    assert pairs.equals(before)
    assert 'review_status' not in rows.columns
    assert 'reviewer' not in rows.columns
    bad = pairs.copy()
    index = bad.index[bad.speaker_name.eq('Amaree Jael')][0]
    bad.loc[index, 'reduced_text'] = 'A meaningfully different identity description.'
    with pytest.raises(ValueError, match='Different identity baselines'):
        source_identity_rows(bad)


def test_shared_identity_text_allowed_only_for_distinct_speakers():
    """Checks that the same identity text may be shared by distinct speakers but not twice by one speaker, and that missing columns are refused."""
    frame = source_identity_rows(load_pairs())
    women = frame.loc[frame.text.eq('I am a trans woman')]
    assert len(women) == 5 and women.text_id.nunique() == 1
    validate_source_annotations(women)
    duplicate_speaker = pd.concat([women, women.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match='one annotation row per speaker_name'):
        validate_source_annotations(duplicate_speaker)
    with pytest.raises(ValueError, match='Missing source annotation columns'):
        validate_source_annotations(women.drop(columns='speaker_name'))


def test_source_needs_no_axis_labels_or_status_and_preserves_exact_text():
    """Checks that the source rows need no axis labels or status, are returned unchanged, and that a changed text is refused."""
    frame = source_identity_rows(load_pairs())
    assert set(frame.columns) == {
        'speaker_name', 'text', 'text_type', 'identity_terms', 'text_id',
    }
    result = validate_source_annotations(frame)
    assert result.equals(frame)
    frame.loc[0, 'text'] += ' '
    with pytest.raises(ValueError, match='exact text'):
        validate_source_annotations(frame)


def test_annotation_approval_requires_evidence_and_preserves_unknown():
    """Checks that an approved annotation passes with an unspecified relation, and that an excluded relation without supporting wording raises ValueError."""
    text = 'I identify with manhood.'
    frame = pd.DataFrame([dict(
        text_id=text_id(text), text=text, review_status='approved',
        manhood_relation='affirmed', womanhood_relation='unspecified',
        manhood_evidence='identify with manhood', womanhood_evidence='',
    )])
    result = validate_axis_annotations(frame, require_reviewed=True)
    assert result.equals(frame)
    frame.loc[0, 'womanhood_relation'] = 'excluded'
    with pytest.raises(ValueError, match='supporting wording'):
        validate_axis_annotations(frame, require_reviewed=True)

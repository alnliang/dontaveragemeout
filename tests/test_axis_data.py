import pandas as pd
import pytest

from averagemeout.axis_data import (
    ANNOTATION_COLUMNS, AXIS_CALIBRATION, AXIS_RELATIONS, AXIS_TARGETS,
    load_axis_calibration, validate_axis_annotations,
)
from averagemeout.data import ROOT, read_csv_exact, text_id


def write(tmp_path, frame):
    path = tmp_path / 'axes.csv'
    frame.to_csv(path, index=False)
    return path


def approved():
    frame = read_csv_exact(AXIS_CALIBRATION)
    return frame.assign(review_status='approved', reviewer='unit-test reviewer')


def test_draft_coverage_and_no_invented_review():
    frame = load_axis_calibration(require_reviewed=False)
    assert len(frame) == 84 and frame.family.nunique() == 12
    assert frame.groupby('split').size().to_dict() == {'test': 21, 'train': 42, 'val': 21}
    assert frame.groupby('family').split.nunique().eq(1).all()
    assert set(frame.target) == set(AXIS_TARGETS)
    assert frame.review_status.eq('pending').all() and frame.reviewer.eq('').all()
    assert frame.source.eq('assistant_drafted_calibration').all()
    for axis in ('manhood', 'womanhood'):
        assert frame[f'{axis}_relation'].isin(AXIS_RELATIONS).all()
    with pytest.raises(PermissionError, match='Unreviewed'):
        load_axis_calibration()


def test_review_approval_and_explicit_exclusion(tmp_path):
    frame = approved()
    frame.loc[0, 'review_status'] = 'excluded'
    result = load_axis_calibration(write(tmp_path, frame))
    assert len(result) == 83 and result.text.tolist() == frame.text.tolist()[1:]
    frame.loc[1, 'reviewer'] = ''
    with pytest.raises(ValueError, match='reviewer'):
        load_axis_calibration(write(tmp_path, frame))


def test_missing_coverage_after_exclusions_rejected(tmp_path):
    frame = approved()
    frame.loc[(frame.split == 'test') & (frame.target == 'genderless'), 'review_status'] = 'excluded'
    with pytest.raises(ValueError, match='coverage'):
        load_axis_calibration(write(tmp_path, frame))


def test_text_hash_and_duplicate_guards(tmp_path):
    frame = approved()
    frame.loc[0, 'text'] += ' '
    with pytest.raises(ValueError, match='exact text'):
        load_axis_calibration(write(tmp_path, frame))
    frame = pd.concat([approved(), approved().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match='Duplicate'):
        load_axis_calibration(write(tmp_path, frame))


def test_family_leakage_rejected(tmp_path):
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
    frame = approved()
    frame.loc[0, column] = value
    with pytest.raises(ValueError, match=match):
        load_axis_calibration(write(tmp_path, frame))


def test_unspecified_cannot_be_relabelled_as_excluded(tmp_path):
    frame = approved()
    idx = frame.index[frame.target == 'nonbinary_unspecified'][0]
    frame.loc[idx, ['manhood_relation', 'womanhood_relation']] = ['excluded', 'excluded']
    frame.loc[idx, ['manhood_evidence', 'womanhood_evidence']] = frame.loc[idx, 'text']
    with pytest.raises(ValueError, match='unspecified is not excluded'):
        load_axis_calibration(write(tmp_path, frame))


def test_annotation_proposals_preserve_text_and_do_not_invent_human_review():
    frame = read_csv_exact(ROOT / 'data/annotations/identity_meanings_template.csv')
    assert len(frame) == 13
    assert frame.text_id.eq(frame.text.map(text_id)).all()
    assert frame.annotation_source.eq('assistant_proposal').all()
    assert frame.reviewer.eq('').all() and frame.review_status.eq('pending').all()
    assert frame.communicated_meaning.ne('').all()
    for axis in ('manhood', 'womanhood'):
        assert frame[f'{axis}_relation'].isin(AXIS_RELATIONS).all()
    # The flagged Sheet1 addition must not silently alter Ash's hashed baseline.
    ash = frame.loc[frame.speakers.eq('Ash')].iloc[0]
    assert ash.proposed_additional_text == 'I "mostly identif[y] as a masculine person"'
    assert ash.proposed_additional_text not in ash.text
    validate_axis_annotations(frame)
    with pytest.raises(PermissionError):
        validate_axis_annotations(frame, require_reviewed=True)


def test_annotation_approval_requires_evidence_and_preserves_unknown():
    text = 'I identify with manhood.'
    frame = pd.DataFrame([dict(
        text_id=text_id(text), text=text, review_status='approved', reviewer='unit-test reviewer',
        manhood_relation='affirmed', womanhood_relation='unspecified',
        manhood_evidence='identify with manhood', womanhood_evidence='',
        other_communicated_meaning='',
    )])
    result = validate_axis_annotations(frame, require_reviewed=True)
    assert result.equals(frame)
    frame.loc[0, 'womanhood_relation'] = 'excluded'
    with pytest.raises(ValueError, match='supporting wording'):
        validate_axis_annotations(frame, require_reviewed=True)

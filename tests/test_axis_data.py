import pandas as pd
import pytest

from averagemeout.axis_data import (
    AXIS_CALIBRATION, AXIS_RELATIONS, AXIS_TARGETS, SOURCE_ANNOTATION_COLUMNS,
    load_axis_calibration, source_identity_rows, validate_axis_annotations,
    validate_source_annotations,
)
from averagemeout.data import ROOT, load_pairs, read_csv_exact, text_id


def write(tmp_path, frame):
    path = tmp_path / 'axes.csv'
    frame.to_csv(path, index=False)
    return path


def approved():
    frame = read_csv_exact(AXIS_CALIBRATION)
    return frame.assign(review_status='approved')


def test_draft_coverage_and_no_invented_review():
    frame = load_axis_calibration(require_reviewed=False)
    assert len(frame) == 84 and frame.family.nunique() == 12
    assert frame.groupby('split').size().to_dict() == {'test': 21, 'train': 42, 'val': 21}
    assert frame.groupby('family').split.nunique().eq(1).all()
    assert set(frame.target) == set(AXIS_TARGETS)
    assert frame.review_status.eq('pending').all()
    assert 'reviewer' not in frame.columns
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
    assert 'reviewer' not in result.columns
    frame.loc[1, 'review_status'] = 'pending'
    with pytest.raises(PermissionError, match='Unreviewed'):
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
    assert list(frame.columns) == list(SOURCE_ANNOTATION_COLUMNS)
    assert len(frame) == 17 and frame.speaker_name.nunique() == 17
    assert frame.text_id.eq(frame.text.map(text_id)).all()
    assert frame.review_status.eq('pending').all()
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
    with pytest.raises(PermissionError):
        validate_source_annotations(frame, require_reviewed=True)


def test_source_identity_rows_preserve_variants_and_reject_different_meanings():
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
    assert rows.review_status.eq('pending').all()
    assert 'reviewer' not in rows.columns
    bad = pairs.copy()
    index = bad.index[bad.speaker_name.eq('Amaree Jael')][0]
    bad.loc[index, 'reduced_text'] = 'A meaningfully different identity description.'
    with pytest.raises(ValueError, match='Different identity baselines'):
        source_identity_rows(bad)


def test_shared_identity_text_allowed_only_for_distinct_speakers():
    frame = source_identity_rows(load_pairs())
    women = frame.loc[frame.text.eq('I am a trans woman')]
    assert len(women) == 5 and women.text_id.nunique() == 1
    validate_source_annotations(women)
    duplicate_speaker = pd.concat([women, women.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match='one annotation row per speaker_name'):
        validate_source_annotations(duplicate_speaker)
    with pytest.raises(ValueError, match='Missing source annotation columns'):
        validate_source_annotations(women.drop(columns='speaker_name'))


def test_source_review_needs_no_axis_labels_and_preserves_exact_text():
    frame = source_identity_rows(load_pairs()).assign(review_status='approved')
    assert set(frame.columns) == {
        'speaker_name', 'text', 'text_type', 'identity_terms', 'review_status', 'text_id',
    }
    result = validate_source_annotations(frame, require_reviewed=True)
    assert result.equals(frame)
    frame.loc[0, 'text'] += ' '
    with pytest.raises(ValueError, match='exact text'):
        validate_source_annotations(frame)


def test_annotation_approval_requires_evidence_and_preserves_unknown():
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

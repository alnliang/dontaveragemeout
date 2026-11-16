"""Numerical and provenance checks on made-up vectors, not empirical findings."""
import numpy as np
import pandas as pd
import pytest

from averagemeout.data import text_id
from averagemeout.exp3_detail_decomposition import analyze_details, decompose_change, semantic_basis


def probe(weights, scale=None, intercept=0):
    weights = np.asarray(weights, dtype=float)
    scale = np.ones(len(weights)) if scale is None else np.asarray(scale, dtype=float)
    return {"coef": (weights * scale)[None], "scale": scale, "mean": np.zeros(len(weights)),
            "intercept": np.array([intercept], dtype=float), "classes": np.array(["excluded", "affirmed"])}


def bundle():
    # Nonperpendicular directions, with scaling deliberately unequal. The binary
    # probe points outside their span and MUST NOT silently join the new basis.
    return {"axes": {"manhood": probe([1, 0, 0, 0], [2, 4, 1, 1], 7),
                     "womanhood": probe([1, 1, 0, 0], [3, 2, 1, 1], -5)},
            "binary_probe": probe([0, 0, 1, 0])}


def fixture_cases(specs=None, n_controls=2):
    """Build exact condition mappings for arbitrary known corrected movements.

    specs rows are (speaker, detail wording, corrected vector, review status).
    Every person deliberately shares the same identity wording, to exercise the
    distinction between an exact text ID and a person ID.
    """
    if specs is None:
        specs = [("person-one", "I play football.", np.array([2., -1., 3., 0.]), "approved")]
    rows, values = [], {}
    identity = "I am a woman."
    identity_id = text_id(identity)
    hi = np.array([1., 2., 0., 0.])
    neutral = [f"Neutral introduction {k}." for k in range(1, n_controls + 1)]
    fillers = [f"Bland filler {j}." for j in range(1, n_controls + 1)]
    nf_values = {}

    def add(speaker, condition, text, vector, detail_id="", iid="", detail="", status="control"):
        tid = text_id(text)
        if tid in values:
            np.testing.assert_allclose(values[tid], vector)
        values[tid] = np.asarray(vector)
        rows.append(dict(group_id=f"{speaker}/{detail_id or iid or condition}", speaker_name=speaker,
                         split="dev", condition=condition, text_id=tid, text=text,
                         detail_id=detail_id, identity_id=iid, detail=detail, review_status=status))

    filler_changes = []
    for j, f in enumerate(fillers, 1):
        var = j - (n_controls + 1) / 2
        filler_changes.append(np.array([0.5, var, .2, 0.]))
        add("", f"F{j}", f, np.array([.1, 0, 0, 0]), detail=f)
    for k, n in enumerate(neutral, 1):
        hn = np.array([0., k, .5, 0.])
        add("", f"N{k}", n, hn, detail=n)
        for j, f in enumerate(fillers, 1):
            hnf = hn + filler_changes[j - 1]
            nf_values[(k, j)] = hnf
            add("", f"N{k}F{j}", n + "\n\n" + f, hnf, detail=f)

    seen = set()
    for speaker, detail, corrected, status in specs:
        did = f"{speaker}/{detail}"
        if speaker not in seen:
            add(speaker, "I", identity, hi, iid=identity_id, status=status)
            for j, f in enumerate(fillers, 1):
                add(speaker, f"IF{j}", identity + "\n\n" + f, hi + filler_changes[j - 1],
                    iid=identity_id, detail=f, status=status)
            seen.add(speaker)
        add(speaker, "A0", detail, np.array([0., 0., 2., 0.]), detail_id=did, detail=detail, status=status)
        for k, n in enumerate(neutral, 1):
            # Neutral corrected change is [1, 0, 2, 0], independent of N.
            hna = np.mean([nf_values[(k, j)] for j in range(1, n_controls + 1)], axis=0)
            hna += np.array([1., 0., 2., 0.])
            add(speaker, f"N{k}A", n + "\n\n" + detail, hna,
                detail_id=did, detail=detail, status=status)
        hia = hi + np.mean(filler_changes, axis=0) + corrected
        add(speaker, "IA", identity + "\n\n" + detail, hia,
            detail_id=did, iid=identity_id, detail=detail, status=status)
    index = pd.DataFrame([{"text_id": tid, "text": next(r["text"] for r in rows if r["text_id"] == tid)}
                          for tid in values])
    return pd.DataFrame(rows), index, np.stack(list(values.values()))


def test_scaled_overlapping_axes_are_jointly_projected_and_binary_is_not_added():
    b = semantic_basis(bundle())
    assert b.shape == (2, 4)
    parallel, remainder = decompose_change(np.array([2., -1., 3., 0.]), b)
    np.testing.assert_allclose(parallel, [2, -1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(remainder, [0, 0, 3, 0], atol=1e-12)
    np.testing.assert_allclose(b @ b.T, np.eye(2), atol=1e-12)


def test_dependent_semantic_directions_have_rank_one():
    b = bundle()
    b["axes"]["womanhood"] = probe([-2, 0, 0, 0])
    basis = semantic_basis(b)
    assert basis.shape == (1, 4)
    on, off = decompose_change([1., 2., 3., 0.], basis)
    np.testing.assert_allclose(on, [1, 0, 0, 0], atol=1e-12)
    np.testing.assert_allclose(off, [0, 2, 3, 0], atol=1e-12)


def test_filler_correction_and_context_difference_are_numerically_correct():
    cond, index, x = fixture_cases()
    out = analyze_details(cond, index, x, bundle())
    e = out["effects"].iloc[0]
    assert e.corrected_manhood == pytest.approx(2)
    assert e.corrected_womanhood == pytest.approx(1)
    assert e.neutral_corrected_manhood == pytest.approx(1)
    assert e.neutral_corrected_womanhood == pytest.approx(1)
    assert e.context_manhood == pytest.approx(1)
    assert e.context_womanhood == pytest.approx(0)
    assert e.corrected_on_axis_norm == pytest.approx(np.sqrt(5))
    assert e.corrected_off_axis_norm == pytest.approx(3)
    assert e.corrected_span_share == pytest.approx(5 / 14)
    assert e.corrected_manhood_F1 == pytest.approx(2)
    assert e.corrected_womanhood_F1 == pytest.approx(1.5)
    assert e.corrected_womanhood_F2 == pytest.approx(.5)
    assert e.n_neutral == 2 and e.n_fillers == 2
    assert len(out["scores"]) == len(cond)


def test_zero_change_has_no_direction_not_an_invented_zero_share():
    cond, index, x = fixture_cases([("a", "Detail.", np.zeros(4), "approved")])
    out = analyze_details(cond, index, x, bundle())
    assert out["effects"].iloc[0].corrected_norm == pytest.approx(0)
    assert np.isnan(out["effects"].iloc[0].corrected_span_share)
    assert out["speakers"].iloc[0].n_valid_corrected_span_share == 0


def test_duplicate_or_missing_controls_fail_instead_of_silently_dropping_a_case():
    cond, index, x = fixture_cases()
    with pytest.raises(ValueError, match="neutral-by-filler"):
        analyze_details(cond.loc[cond.condition != "N2F1"], index, x, bundle())
    with pytest.raises(ValueError, match="Duplicate condition"):
        analyze_details(pd.concat([cond, cond.loc[cond.condition == "IA"]]), index, x, bundle())
    bad = cond.copy()
    bad.loc[bad.condition == "IA", "text"] += " altered"
    with pytest.raises(ValueError, match="text_id"):
        analyze_details(bad, index, x, bundle())


def test_missing_saved_vector_and_wrong_detail_assembly_fail():
    cond, index, x = fixture_cases()
    with pytest.raises(ValueError, match="Missing saved"):
        analyze_details(cond, index.iloc[:-1], x[:-1], bundle())
    bad = cond.copy()
    bad.loc[bad.condition == "N1A", "detail"] = "Different words."
    with pytest.raises(ValueError, match="same exact detail span"):
        analyze_details(bad, index, x, bundle())


def test_speaker_averages_are_equal_weight_and_identical_identity_text_keeps_people_separate():
    specs = [("one", "Detail A.", np.array([1., 0., 0., 0.]), "approved"),
             ("one", "Detail B.", np.array([3., 0., 0., 0.]), "approved"),
             ("two", "Detail C.", np.array([10., 0., 0., 0.]), "unreviewed")]
    cond, index, x = fixture_cases(specs)
    out = analyze_details(cond, index, x, bundle())
    assert len(out["effects"]) == 3
    # Speaker one averages 2; speaker two averages 10. Equal-person average is 6,
    # rather than the equal-case average 14/3.
    assert out["summary"].iloc[0].corrected_manhood == pytest.approx(6)
    assert out["summary"].iloc[0].n_speakers == 2
    assert out["summary"].iloc[0].n_cases == 3
    assert out["summary"].iloc[0].n_unreviewed == 1


def test_optional_token_means_are_compared_without_axis_scores():
    cond, index, x = fixture_cases(n_controls=1)
    tx = np.zeros_like(x)
    pos = {tid: i for i, tid in enumerate(index.text_id)}
    for r in cond.itertuples():
        if r.condition == "IA":
            tx[pos[r.text_id]] = [0, 0, 3, 0]
        elif r.condition == "IF1":
            tx[pos[r.text_id]] = [0, 0, 1, 0]
    out = analyze_details(cond, index, x, bundle(), token_index=index, token_states=tx)
    row = out["effects"].iloc[0]
    assert row.token_context_norm == pytest.approx(3)
    assert row.token_filler_context_norm_mean == pytest.approx(1)
    assert row.token_context_minus_mean_filler_norm == pytest.approx(2)
    assert not any("token" in col and "logit" in col for col in out["effects"])
    with pytest.raises(ValueError, match="both token"):
        analyze_details(cond, index, x, bundle(), token_index=index)


def test_mismatched_probe_dimensions_and_nonfinite_states_fail():
    cond, index, x = fixture_cases()
    bad = x.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        analyze_details(cond, index, bad, bundle())
    with pytest.raises(ValueError, match="dimensions"):
        analyze_details(cond, index, x[:, :3], bundle())


def test_orphan_detail_conditions_and_incorrect_global_control_scope_fail():
    cond, index, x = fixture_cases([
        ("one", "Detail A.", np.ones(4), "approved"),
        ("one", "Detail B.", np.zeros(4), "approved")])
    # Removing one IA must not silently drop the detail's other conditions.
    bad = cond.loc[~((cond.condition == "IA") & (cond.detail == "Detail A."))]
    with pytest.raises(ValueError, match="without an identity-plus-detail"):
        analyze_details(bad, index, x, bundle())
    bad = cond.copy()
    bad.loc[bad.condition == "N1", "speaker_name"] = "one"
    with pytest.raises(ValueError, match="Shared neutral/filler"):
        analyze_details(bad, index, x, bundle())


def test_split_summaries_never_pool_people_across_splits():
    c1, i1, x1 = fixture_cases([("dev-person", "Dev detail.", np.array([2., 0, 0, 0]), "approved")])
    c2, i2, x2 = fixture_cases([("test-person", "Heldout detail.", np.array([8., 0, 0, 0]), "approved")])
    c2["split"] = "heldout"
    combined = pd.concat([i1.assign(vector=list(x1)), i2.assign(vector=list(x2))]).drop_duplicates("text_id")
    out = analyze_details(pd.concat([c1, c2], ignore_index=True), combined[["text_id", "text"]],
                          np.stack(combined.vector), bundle())
    means = out["summary"].set_index("split").corrected_manhood
    assert means["dev"] == pytest.approx(2)
    assert means["heldout"] == pytest.approx(8)

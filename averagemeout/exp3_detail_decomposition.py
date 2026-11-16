"""Compare detail changes with bland controls using already saved activations.

This module never runs or trains Qwen. It applies the frozen Experiment 1
manhood/womanhood probes at their calibrated prompt-end location. Movement is
split along the JOINT span of those two raw-space directions and elsewhere.
The older binary direction is deliberately not added to this span.

For each identity I, detail A, neutral introduction N, and filler F, the main
vector comparison is h(IA) - mean_F h(IF). The context comparison subtracts
mean_N h(NA) - mean_N,F h(NF). Raw changes are retained as well. The optional
detail-token comparison uses saved token means descriptively; no prompt-end
probe is applied to token means. These measurements do not identify erased
identities, a new semantic dimension, or the model's generated answer.
"""
import re

import numpy as np
import pandas as pd

from averagemeout import probes
from averagemeout.activation_cache import validate_index
from averagemeout.data import text_id


AXES = ("manhood", "womanhood")
REQUIRED = ("group_id", "speaker_name", "split", "condition", "text_id", "text",
            "detail_id", "identity_id", "detail")


def _states(index, states, name):
    """Check that each exact input text has one finite saved vector."""
    validate_index(index)
    x = np.asarray(states, dtype=np.float64)
    if x.ndim != 2 or len(x) != len(index) or not np.isfinite(x).all():
        raise ValueError(f"{name}: expected one finite vector per index row")
    return x, {tid: i for i, tid in enumerate(index.text_id)}


def semantic_basis(bundle):
    """Return nonoverlapping unit directions spanning ONLY the two semantic probes.

    Dividing weights by feature scales expresses each rule in original vector
    coordinates. Normalizing each direction before SVD prevents arbitrary score
    units from deciding whether a second direction is present. A zero direction
    is rejected: it is not a usable semantic measurement.
    """
    directions = []
    for name in AXES:
        p = bundle["axes"][name]
        coef = np.asarray(p["coef"], dtype=float)
        scale = np.asarray(p["scale"], dtype=float)
        mean = np.asarray(p["mean"], dtype=float)
        intercept = np.asarray(p["intercept"], dtype=float)
        if (coef.ndim != 2 or coef.shape[0] != 1 or scale.shape != coef.shape[1:]
                or mean.shape != scale.shape or intercept.shape != (1,)
                or list(np.asarray(p["classes"]).astype(str)) != ["excluded", "affirmed"]):
            raise ValueError(f"{name}: expected an oriented affirmed/excluded probe")
        if (not all(np.isfinite(v).all() for v in (coef, scale, mean, intercept))
                or np.any(scale <= 0)):
            raise ValueError(f"{name}: invalid probe weights/scales")
        d = coef[0] / scale
        norm = np.linalg.norm(d)
        if not np.isfinite(norm) or norm <= np.finfo(float).eps:
            raise ValueError(f"{name}: zero or invalid semantic direction")
        directions.append(d / norm)
    if directions[0].shape != directions[1].shape:
        raise ValueError("Semantic probe dimensions differ")
    _, singular, vt = np.linalg.svd(np.stack(directions), full_matrices=False)
    return vt[singular > singular.max() * 1e-10]


def decompose_change(change, basis):
    """Return the on-direction and remaining vectors without double counting."""
    change = np.asarray(change, dtype=float)
    basis = np.asarray(basis, dtype=float)
    if (change.ndim not in (1, 2) or basis.ndim != 2
            or change.shape[-1] != basis.shape[1]
            or not np.isfinite(change).all() or not np.isfinite(basis).all()
            or not np.allclose(basis @ basis.T, np.eye(len(basis)), atol=1e-9)):
        raise ValueError("Expected finite changes and nonoverlapping unit basis rows")
    parallel = (change @ basis.T) @ basis
    return parallel, change - parallel


def _geometry(change, basis, prefix):
    parallel, residual = decompose_change(change, basis)
    norm = float(np.linalg.norm(change))
    on = float(np.linalg.norm(parallel))
    off = float(np.linalg.norm(residual))
    return {f"{prefix}_norm": norm, f"{prefix}_on_axis_norm": on,
            f"{prefix}_off_axis_norm": off,
            f"{prefix}_span_share": float(np.clip((on / norm) ** 2, 0, 1)) if norm > 0 else np.nan}


def _one(rows, description):
    """Shared exact texts may occur in several mappings; conflicting texts may not."""
    if rows.empty:
        raise ValueError(f"Missing condition: {description}")
    if len(rows[["text_id", "text", "detail"]].drop_duplicates()) != 1:
        raise ValueError(f"Conflicting condition rows: {description}")
    return rows.iloc[0]


def _numbered(rows, pattern, description):
    out = {}
    for label, part in rows.groupby("condition", sort=False):
        match = re.fullmatch(pattern, label)
        if match:
            key = tuple(int(g) for g in match.groups())
            if key in out:
                raise ValueError(f"Duplicate control number: {description} {label}")
            out[key] = _one(part, f"{description} {label}")
    return out


def _expect(row, expected, description):
    if row.text != expected:
        raise ValueError(f"Exact text assembly differs: {description}")


def _spread(x):
    """Average distance from the controls' own mean; zero for a single control."""
    return float(np.linalg.norm(x - x.mean(axis=0), axis=1).mean())


def _summaries(effects):
    """Keep speakers equally weighted, with signed and absolute changes visible."""
    identifiers = {"split", "speaker_name", "identity_id", "detail_id", "review_status",
                   "identity_text", "detail_text", "i_text_id", "ia_text_id", "a0_text_id",
                   "neutral_conditions", "filler_conditions"}
    values = [c for c in effects if c not in identifiers and pd.api.types.is_numeric_dtype(effects[c])]
    groups = ["split", "speaker_name"]
    grouped = effects.groupby(groups, sort=True, dropna=False)
    speaker = grouped[values].mean().reset_index()
    counts = grouped.agg(n_cases=("detail_id", "size"),
                         n_unreviewed=("review_status", lambda x: int((x != "approved").sum()))).reset_index()
    speaker = speaker.merge(counts, on=groups, validate="one_to_one")
    # A zero change has no direction, so its share is missing rather than zero.
    # Report valid counts instead of hiding the smaller denominator in averages.
    nullable = [c for c in values if effects[c].isna().any()]
    if nullable:
        valid = grouped[nullable].count().rename(columns={c: f"n_valid_{c}" for c in nullable}).reset_index()
        speaker = speaker.merge(valid, on=groups, validate="one_to_one")
    summary = speaker.groupby("split", sort=True)[values].mean().reset_index()
    totals = speaker.groupby("split", sort=True).agg(
        n_speakers=("speaker_name", "size"), n_cases=("n_cases", "sum"),
        n_unreviewed=("n_unreviewed", "sum")).reset_index()
    summary = summary.merge(totals, on="split", validate="one_to_one")
    if nullable:
        valid = speaker.groupby("split", sort=True)[nullable].count().rename(
            columns={c: f"n_speakers_valid_{c}" for c in nullable}).reset_index()
        summary = summary.merge(valid, on="split", validate="one_to_one")
    summary["aggregation"] = "equal speaker weight after within-speaker mean"
    return speaker, summary


def analyze_details(conditions, index, states, bundle, *, token_index=None, token_states=None):
    """Analyze one or more splits without fitting or choosing any model settings.

    Conditions use the existing detail-only names I, IA, A0, N1A, IF1, N1,
    N1F1, F1 (and further numbered controls). Every detail requires the complete
    neutral-by-filler control set. The caller checks file/model provenance;
    this function checks exact text mappings and mathematical inputs.

    Returns four tables: scores for every condition, effects for each unique
    speaker/identity/detail, within-speaker means, and equal-speaker summaries.
    Unreviewed rows remain explicitly marked; permission to include them is a
    runner decision. No semantic label is assigned from movement alone.
    """
    if not set(REQUIRED).issubset(conditions) or conditions.empty:
        raise ValueError(f"Conditions require nonempty columns {REQUIRED}")
    cond = conditions.copy()
    if cond[list(REQUIRED)].isna().any().any():
        raise ValueError("Condition metadata cannot be missing; use empty strings explicitly")
    if not all(isinstance(s, str) for s in cond.text):
        raise ValueError("Condition texts must be exact strings")
    if cond.text.map(text_id).tolist() != cond.text_id.tolist():
        raise ValueError("Condition text_id does not match exact text")
    if not set(cond["split"]).issubset({"dev", "heldout", "silver"}):
        raise ValueError("Unknown experiment split")
    allowed = r"(?:I|IA|A0|N[1-9]\d*A|IF[1-9]\d*|N[1-9]\d*|F[1-9]\d*|N[1-9]\d*F[1-9]\d*)"
    if not all(isinstance(name, str) and re.fullmatch(allowed, name) for name in cond.condition):
        raise ValueError("Unknown detail-decomposition condition name")
    global_controls = cond.condition.str.fullmatch(r"(?:N[1-9]\d*|F[1-9]\d*|N[1-9]\d*F[1-9]\d*)")
    if (cond.loc[global_controls, ["speaker_name", "identity_id", "detail_id"]] != "").any().any():
        raise ValueError("Shared neutral/filler controls must not carry narrator IDs")
    cond["review_status"] = cond.get("review_status", pd.Series("unreviewed", index=cond.index)).fillna("unreviewed")
    condition_keys = ["split", "speaker_name", "identity_id", "detail_id", "condition"]
    if cond.duplicated(condition_keys).any():
        raise ValueError("Duplicate condition mapping")
    cases = cond.loc[cond.condition == "IA"].copy()
    keys = ["split", "speaker_name", "identity_id", "detail_id"]
    if cases.empty or cases.duplicated(keys).any():
        raise ValueError("Expected unique identity/detail cases")
    if (cases[["speaker_name", "identity_id", "detail_id"]] == "").any().any():
        raise ValueError("Every IA needs a speaker, identity_id, and detail_id")
    if (cases.groupby("speaker_name")["split"].nunique() > 1).any():
        raise ValueError("A speaker appears in multiple experiment splits")
    detail_keys = ["split", "speaker_name", "detail_id"]
    known_details = set(cases[detail_keys].itertuples(index=False, name=None))
    present_details = set(cond.loc[cond.detail_id != "", detail_keys].itertuples(index=False, name=None))
    if present_details != known_details:
        raise ValueError("Detail conditions without an identity-plus-detail case")
    identity_keys = ["split", "speaker_name", "identity_id"]
    known_identities = set(cases[identity_keys].itertuples(index=False, name=None))
    present_identities = set(cond.loc[cond.identity_id != "", identity_keys].itertuples(index=False, name=None))
    if present_identities != known_identities:
        raise ValueError("Identity controls without an identity-plus-detail case")
    x, positions = _states(index, states, "prompt-end cache")
    missing = set(cond.text_id) - set(positions)
    if missing:
        raise ValueError(f"Missing saved vectors for {len(missing)} condition texts")
    exact = index.set_index("text_id").text
    if any(exact.loc[r.text_id] != r.text for r in cond.itertuples()):
        raise ValueError("Conditions and saved exact texts differ")
    basis = semantic_basis(bundle)
    if basis.shape[1] != x.shape[1]:
        raise ValueError("Probe and activation dimensions differ")
    coordinates = np.column_stack([probes.decision(bundle["axes"][a], x)[:, 0] for a in AXES])
    if not np.isfinite(coordinates).all():
        raise ValueError("Nonfinite axis scores")
    scores = cond.copy()
    loc = [positions[tid] for tid in cond.text_id]
    for j, axis in enumerate(AXES):
        scores[f"axis_{axis}_logit"] = coordinates[loc, j]

    tx, tpos = None, None
    if (token_index is None) != (token_states is None):
        raise ValueError("Provide both token_index and token_states, or neither")
    if token_index is not None:
        tx, tpos = _states(token_index, token_states, "detail-token cache")
        if tx.shape[1] != x.shape[1] or set(cond.text_id) - set(tpos):
            raise ValueError("Detail-token cache dimensions or exact text coverage differ")
        texact = token_index.set_index("text_id").text
        if any(texact.loc[r.text_id] != r.text for r in cond.itertuples()):
            raise ValueError("Detail-token cache exact texts differ")

    def H(row):
        return x[positions[row.text_id]]

    def C(row):
        return coordinates[positions[row.text_id]]

    def T(row):
        return tx[tpos[row.text_id]]

    output = []
    for case in cases.sort_values(keys).itertuples(index=False):
        shared = cond.loc[cond["split"] == case.split]
        identity_rows = shared.loc[(shared.identity_id == case.identity_id)
                                   & (shared.speaker_name == case.speaker_name)]
        detail_rows = shared.loc[(shared.detail_id == case.detail_id)
                                 & (shared.speaker_name == case.speaker_name)]
        identity = _one(identity_rows.loc[identity_rows.condition == "I"], "I")
        if case.identity_id != identity.text_id or not case.detail.strip():
            raise ValueError("Identity ID must identify I and detail must be nonempty")
        _expect(case, identity.text + "\n\n" + case.detail, "IA")
        alone = _one(detail_rows.loc[detail_rows.condition == "A0"], "A0")
        _expect(alone, case.detail, "A0")
        neutral = _numbered(shared, r"N([1-9]\d*)", "neutral")
        filler = _numbered(shared, r"F([1-9]\d*)", "filler")
        na = _numbered(detail_rows, r"N([1-9]\d*)A", "neutral + detail")
        ifs = _numbered(identity_rows, r"IF([1-9]\d*)", "identity + filler")
        nfs = _numbered(shared, r"N([1-9]\d*)F([1-9]\d*)", "neutral + filler")
        ks, js = sorted(neutral), sorted(filler)
        if not ks or not js or set(na) != set(neutral) or set(ifs) != set(filler):
            raise ValueError("Missing or inconsistent neutral/detail/filler controls")
        expected_nf = {(k[0], j[0]) for k in ks for j in js}
        if set(nfs) != expected_nf:
            raise ValueError("Missing or inconsistent neutral-by-filler controls")
        for k in ks:
            _expect(na[k], neutral[k].text + "\n\n" + case.detail, "NA")
            if na[k].detail != case.detail:
                raise ValueError("NA must identify the same exact detail span")
        for j in js:
            _expect(ifs[j], identity.text + "\n\n" + filler[j].text, "IF")
            if ifs[j].detail != filler[j].text:
                raise ValueError("IF detail span differs from its filler")
            for k in ks:
                row = nfs[(k[0], j[0])]
                _expect(row, neutral[k].text + "\n\n" + filler[j].text, "NF")
                if row.detail != filler[j].text:
                    raise ValueError("NF detail span differs from its filler")
        h_i, h_ia = H(identity), H(case)
        h_if = np.stack([H(ifs[j]) for j in js])
        h_n = np.stack([H(neutral[k]) for k in ks])
        h_na = np.stack([H(na[k]) for k in ks])
        h_nf = np.stack([[H(nfs[(k[0], j[0])]) for j in js] for k in ks])
        raw = h_ia - h_i
        filler_change = h_if.mean(axis=0) - h_i
        corrected = raw - filler_change
        neutral_corrected = h_na.mean(axis=0) - h_nf.mean(axis=(0, 1))
        context = corrected - neutral_corrected
        row = {"split": case.split, "speaker_name": case.speaker_name,
               "identity_id": case.identity_id, "detail_id": case.detail_id,
               "review_status": case.review_status, "identity_text": identity.text,
               "detail_text": case.detail, "i_text_id": identity.text_id,
               "ia_text_id": case.text_id, "a0_text_id": alone.text_id,
               "n_neutral": len(ks), "n_fillers": len(js), "span_rank": len(basis),
               "n_features": x.shape[1],
               "neutral_conditions": ";".join(neutral[k].condition for k in ks),
               "filler_conditions": ";".join(filler[j].condition for j in js),
               "filler_effect_spread": _spread(h_if - h_i),
               "neutral_detail_effect_spread": _spread(h_na - h_n),
               "neutral_corrected_effect_spread": _spread(h_na - h_nf.mean(axis=1))}
        for prefix, v in (("raw", raw), ("filler", filler_change), ("corrected", corrected),
                          ("neutral_corrected", neutral_corrected), ("context", context)):
            row.update(_geometry(v, basis, prefix))
        c_i, c_ia = C(identity), C(case)
        c_if = np.stack([C(ifs[j]) for j in js])
        c_n = np.stack([C(neutral[k]) for k in ks])
        c_na = np.stack([C(na[k]) for k in ks])
        c_nf = np.stack([[C(nfs[(k[0], j[0])]) for j in js] for k in ks])
        for a, axis in enumerate(AXES):
            for label, value in (("I", c_i[a]), ("IA", c_ia[a]), ("A0", C(alone)[a]),
                                 ("IF_mean", c_if[:, a].mean()), ("N_mean", c_n[:, a].mean()),
                                 ("NA_mean", c_na[:, a].mean()), ("NF_mean", c_nf[:, :, a].mean())):
                row[f"score_{label}_{axis}"] = float(value)
            d = float(c_ia[a] - c_i[a])
            f = float(c_if[:, a].mean() - c_i[a])
            nd = float((c_na[:, a] - c_n[:, a]).mean())
            nf = float((c_nf[:, :, a] - c_n[:, None, a]).mean())
            measures = {"delta": d, "filler_delta": f, "corrected": d - f,
                        "neutral_delta": nd, "neutral_filler_delta": nf,
                        "neutral_corrected": nd - nf, "context": (d - f) - (nd - nf),
                        "identity_offset_from_neutral": float(c_i[a] - c_n[:, a].mean())}
            for name, value in measures.items():
                row[f"{name}_{axis}"] = value
                row[f"abs_{name}_{axis}"] = abs(value)
            for j, control in enumerate(js):
                row[f"corrected_{axis}_F{control[0]}"] = float(c_ia[a] - c_if[j, a])
        if tx is not None:
            m_na = np.stack([T(na[k]) for k in ks])
            token_context = T(case) - m_na.mean(axis=0)
            filler_contexts = np.stack([T(ifs[j]) - np.stack(
                [T(nfs[(k[0], j[0])]) for k in ks]).mean(axis=0) for j in js])
            row.update(token_context_norm=float(np.linalg.norm(token_context)),
                       token_neutral_spread=_spread(m_na),
                       token_filler_context_norm_mean=float(np.linalg.norm(filler_contexts, axis=1).mean()),
                       token_context_minus_mean_filler_norm=float(np.linalg.norm(
                           token_context - filler_contexts.mean(axis=0))))
        output.append(row)
    effects = pd.DataFrame(output)
    speaker, summary = _summaries(effects)
    return {"scores": scores, "effects": effects, "speakers": speaker, "summary": summary}

"""Cancel-or-new-dimension decomposition of how a detail changes an identity text (CPU, frozen axes, raw states).

Per detail A added to identity I (h = last-token layer states), with neutral prefixes N_k:
  kappa           share of the identity's own displacement from neutral on the (manhood, womanhood) logits that the
                  detail removes (1 cancels, 0 leaves it, <0 strengthens); perp = movement perpendicular to it
  share_gender    share of |h(I+A)-h(I)|^2 inside the gender subspace (manhood, womanhood, binary probe directions)
  retained_*      the frozen 7-target views predict the same class for I+A as for I
  cos_with_without, interaction_ratio, interaction_share_gender
                  e_with = h(I+A)-h(I) against e_without = mean_k h(N_k+A)-h(N_k)
Logits are affine readouts and cosines are anisotropic: read them against the nulls returned here
(null_share_random, cos_mismatch, noise_cos), not against 0 or 1 alone.
"""
import numpy as np

from averagemeout import probes
from averagemeout.identity_axes import AXES, transform_view


def raw_direction(p):
    """Raw-state gradient of a frozen linear probe's first logit."""
    return np.asarray(p["coef"][0], dtype=float) / np.asarray(p["scale"], dtype=float)


def gender_basis(bundle):
    """Orthonormal basis (3, d) of the span of the manhood, womanhood and binary-probe directions."""
    dirs = np.stack([raw_direction(bundle["axes"][a]) for a in AXES] + [raw_direction(bundle["binary_probe"])])
    _, sv, vt = np.linalg.svd(dirs, full_matrices=False)
    return vt[sv > 1e-9 * sv.max()]


def axis_coords(bundle, X):
    return np.column_stack([probes.decision(bundle["axes"][a], X)[:, 0] for a in AXES])


def predicted_targets(bundle, X, view):
    p = bundle["models"][view]
    return np.asarray(p["classes"])[np.argmax(probes.decision(p, transform_view(bundle, X, view)), axis=1)]


def _share(v, basis):
    n2 = (v ** 2).sum(axis=-1)
    return np.where(n2 > 0, ((v @ basis.T) ** 2).sum(axis=-1) / np.where(n2 > 0, n2, 1), np.nan)


def _cos(a, b):
    d = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.where(d > 0, (a * b).sum(axis=-1) / np.where(d > 0, d, 1), np.nan)


def random_share_null(d, k, n=200, seed=618):
    """Mean share of a random vector inside a random k-dimensional subspace (about k/d)."""
    rng = np.random.default_rng(seed)
    q = np.linalg.qr(rng.standard_normal((d, k)))[0].T
    return float(_share(rng.standard_normal((n, d)), q).mean())


def detail_effects(h_I, h_IA, h_A0, h_NA, h_N, basis, coords, targets=None, partner=None):
    """Effects of n details. h_I, h_IA, h_A0: (n, d); h_NA: (n, K, d) states of N_k+A; h_N: (K, d) states of N_k.
    coords(X) -> (m, 2) logits; targets: optional dict view -> function X -> predicted classes;
    partner: optional index array (n,) of another detail of the same speaker, for the mismatch null."""
    n, K, d = h_NA.shape
    c_N = coords(h_N).mean(axis=0)
    d_I = coords(h_I) - c_N
    delta = coords(h_IA) - coords(h_I)
    dd = (d_I ** 2).sum(axis=1)
    ok = dd > 0
    safe = np.where(ok, dd, 1)
    kappa = np.where(ok, -(delta * d_I).sum(axis=1) / safe, np.nan)
    along = (delta * d_I).sum(axis=1) / safe
    perp = np.where(ok, np.linalg.norm(delta - along[:, None] * d_I, axis=1) / np.sqrt(safe), np.nan)
    e_with = h_IA - h_I
    e_k = h_NA - h_N[None]
    e_without = e_k.mean(axis=1)
    res = {"kappa": kappa, "perp_ratio": perp, "identity_offset": np.sqrt(dd),
           "share_gender": _share(e_with, basis),
           "share_gender_detail_alone": _share(e_without, basis),
           "cos_with_without": _cos(e_with, e_without),
           "interaction_ratio": np.linalg.norm(e_with - e_without, axis=1) / np.maximum(np.linalg.norm(e_without, axis=1), 1e-12),
           "interaction_share_gender": _share(e_with - e_without, basis),
           "noise_cos": np.nanmean([_cos(e_k[:, i], e_k[:, j]) for i in range(K) for j in range(i + 1, K)], axis=0) if K > 1 else np.full(n, np.nan),
           "null_share_random": np.full(n, random_share_null(d, basis.shape[0])),
           "A_alone_minus_neutral_manhood": coords(h_A0)[:, 0] - c_N[0],
           "A_alone_minus_neutral_womanhood": coords(h_A0)[:, 1] - c_N[1],
           "delta_manhood": delta[:, 0], "delta_womanhood": delta[:, 1]}
    if partner is not None:
        res["cos_mismatch"] = _cos(e_with, e_without[partner])
    for view, f in (targets or {}).items():
        res[f"retained_{view}"] = (f(h_I) == f(h_IA)).astype(float)
    return res


def token_effects(m_IA, m_NA, basis):
    """Exploratory readout at the detail's own tokens (mean states over the detail span, geometry only, no axis logits).
    m_IA: (n, d); m_NA: (n, K, d) the same detail after each neutral sentence. identity effect = how far the identity
    moves the detail-token state, relative to the norm of the neutral-context state; tok_noise = the spread of the
    detail-token state across the K neutral sentences, the floor to read the effect against."""
    ref = m_NA.mean(axis=1)
    scale = np.maximum(np.linalg.norm(ref, axis=1), 1e-12)
    diff = m_IA - ref
    return {"tok_identity_effect": np.linalg.norm(diff, axis=1) / scale,
            "tok_noise": np.linalg.norm(m_NA - ref[:, None], axis=2).mean(axis=1) / scale,
            "tok_gender_share": _share(diff, basis)}

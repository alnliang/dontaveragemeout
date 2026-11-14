"""Test a specified two-axis linear representation hypothesis at a frozen site.

Coordinates are learned logits for *communicated* identification with manhood
and womanhood. They are not an amount of a person's gender. Only explicitly
affirmed/excluded relations train those axes; missing information is not a zero
or an exclusion. The downstream seven-target task can expose distinctions the
proposed axes do not preserve, including genderless versus other gender.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

from averagemeout import probes
from averagemeout import exp1_representations as R

AXES = ("manhood", "womanhood")
VIEWS = ("binary_only", "semantic_difference", "semantic_2d", "generic_1d", "generic_2d", "full")
TARGETS = ("man_only", "woman_only", "both", "genderless", "other_gender",
           "nonbinary_unspecified", "unspecified")
RELATIONS = ("affirmed", "excluded", "unspecified", "unclear")
KNOWN_RELATIONS = ("affirmed", "excluded")
REQUIRED = ("text_id", "text", "split", "family", "target",
            "manhood_relation", "womanhood_relation")
LIMITATIONS = [
    "The semantic axes are supervised measurements of communicated meanings, not discovered natural gender coordinates.",
    "Logits measure evidence for a trained textual distinction; they are not a person's degree of manhood or womanhood.",
    "Unspecified and unclear relations never train an axis as exclusions; low logits do not establish genderlessness.",
    "The two semantic directions may be correlated or rank deficient; orthogonality is not imposed.",
    "The generic two-dimensional control is train-only unsupervised PCA, not an optimal arbitrary two-dimensional representation.",
    "The semantic-difference control is womanhood logit minus manhood logit without rescaling; it is a specified contrast, not an optimal scalar and the axes' logit scales can differ.",
    "Views differ in supervision and capacity; predictive advantage alone does not establish the model's true geometry.",
    "The full view is a linear readout upper comparator, not the model's complete information or a nonlinear upper bound.",
    "The layer and original binary direction are inherited from an earlier workflow; conclusions are conditional on that frozen site.",
    "Neither a successful probe nor a plot establishes causal use; intervention tests remain separate.",
    "Calibration validation selects hyperparameters for both axes and downstream readouts; only a frozen test evaluation assesses held-out performance.",
]


def _matrix(X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError("Activations must be a finite [n_texts, hidden_size] matrix")
    return X


def _validate_rows(cal, X, parts):
    missing = set(REQUIRED) - set(cal.columns)
    if missing:
        raise ValueError(f"Identity-axis calibration is missing columns: {sorted(missing)}")
    if len(cal) != len(X) or cal["text_id"].duplicated().any():
        raise ValueError("Calibration and activations must align with unique text IDs")
    if cal[list(REQUIRED)].isna().any().any():
        raise ValueError("Calibration fields cannot be missing; use unspecified or unclear explicitly")
    if not set(cal["split"]).issubset({"train", "val", "test"}):
        raise ValueError("Calibration splits must be train, val, or test")
    for part in parts:
        selected = cal.loc[cal["split"] == part]
        if selected.empty:
            raise ValueError(f"No {part} calibration examples")
        unknown = set(selected["target"]) - set(TARGETS)
        if unknown:
            raise ValueError(f"Unknown {part} targets: {sorted(unknown)}")
        for axis in AXES:
            unknown = set(selected[f"{axis}_relation"]) - set(RELATIONS)
            if unknown:
                raise ValueError(f"Unknown {part} {axis} relations: {sorted(unknown)}")


def _positive_affirmation(p):
    """Orient a binary logit so positive always means affirmed, not excluded."""
    classes = list(np.asarray(p["classes"]).astype(str))
    if set(classes) != set(KNOWN_RELATIONS) or np.asarray(p["coef"]).shape[0] != 1:
        raise ValueError("Semantic axes require exactly affirmed/excluded binary classes")
    sign = 1.0 if classes[1] == "affirmed" else -1.0
    result = {key: np.array(value, copy=True) for key, value in p.items()}
    result["coef"] *= sign
    result["intercept"] *= sign
    result["classes"] = np.array(["excluded", "affirmed"])
    return result


def _axis_values(bundle, X):
    return np.column_stack([probes.decision(bundle["axes"][axis], X)[:, 0] for axis in AXES])


def transform_view(bundle, X, view):
    """Use only frozen affine transformations; semantic axes remain nonorthogonal."""
    X = _matrix(X)
    p = bundle["projection"]
    center, direction = np.asarray(p["center"]), np.asarray(p["direction"])
    components = np.asarray(p["pca_components"])
    if center.shape != (X.shape[1],) or direction.shape != center.shape or components.shape != (2, X.shape[1]):
        raise ValueError("Frozen projection and activation hidden sizes do not match")
    if not all(np.isfinite(v).all() for v in (center, direction, components)):
        raise ValueError("Frozen projection must be finite")
    centered = X - center
    if view == "binary_only":
        return centered @ direction[:, None]
    if view == "semantic_2d":
        return _axis_values(bundle, X)
    if view == "semantic_difference":
        axes = _axis_values(bundle, X)
        return (axes[:, 1] - axes[:, 0])[:, None]
    if view == "generic_1d":
        return centered @ components[:1].T
    if view == "generic_2d":
        return centered @ components.T
    if view == "full":
        return centered
    raise ValueError(f"Unknown identity-axis view: {view}")


def fit_comparison(cal, X, binary_probe, Cs):
    """Fit axes/projections/readouts on train; select regularization on val only.

    Review approval and text/split provenance are enforced by the runner before
    this numerical routine. Test targets, relations and activations are never
    used to fit or select a model. All seven downstream targets must be covered
    in both train and validation. Only known axis relations train each axis.
    """
    X = _matrix(X)
    _validate_rows(cal, X, ("train", "val"))
    Cs = [float(c) for c in Cs]
    if not Cs or any(not np.isfinite(c) or c <= 0 for c in Cs):
        raise ValueError("C grid must contain finite positive values")
    train, val = (cal["split"].to_numpy() == part for part in ("train", "val"))
    for part, mask in (("train", train), ("val", val)):
        if set(cal.loc[mask, "target"]) != set(TARGETS):
            raise ValueError(f"Every identity target must appear in {part}")
    if min(X[train].shape) < 2:
        raise ValueError("Two-dimensional comparisons need at least two training states and features")
    projection = R.fit_views(X[train], binary_probe)
    pca = PCA(n_components=2, svd_solver="full").fit(X[train])
    projection["pca_components"] = pca.components_.copy()
    axes, axis_selection = {}, {}
    for axis in AXES:
        relation = cal[f"{axis}_relation"].to_numpy()
        known = np.isin(relation, KNOWN_RELATIONS)
        axis_train, axis_val = train & known, val & known
        for part, mask in (("train", axis_train), ("val", axis_val)):
            if set(relation[mask]) != set(KNOWN_RELATIONS):
                raise ValueError(f"Both affirmed and excluded {axis} relations must appear in {part}")
        fit = probes.best_C(X[axis_train], relation[axis_train], X[axis_val], relation[axis_val], Cs)
        axes[axis] = _positive_affirmation(fit["probe"])
        axis_selection[axis] = {
            "C": float(fit["C"]), "val_log_loss": float(fit["loss"]),
            "n_train_known": int(axis_train.sum()), "n_val_known": int(axis_val.sum()),
            "n_train_unspecified_or_unclear": int((train & ~known).sum()),
            "n_val_unspecified_or_unclear": int((val & ~known).sum()),
        }
    normals = np.stack([axes[a]["coef"][0] / axes[a]["scale"] for a in AXES])
    norms = np.linalg.norm(normals, axis=1)
    cosine = (float(np.dot(normals[0], normals[1]) / np.prod(norms))
              if np.all(norms > np.finfo(float).eps) else None)
    bundle = {"projection": projection, "axes": axes, "binary_probe": binary_probe, "models": {}}
    selection = {}
    y = cal["target"].to_numpy()
    for view in VIEWS:
        Xt, Xv = (transform_view(bundle, X[mask], view) for mask in (train, val))
        fit = probes.best_C(Xt, y[train], Xv, y[val], Cs)
        bundle["models"][view] = fit["probe"]
        selection[view] = {"C": float(fit["C"]), "val_log_loss": float(fit["loss"]),
                           "input_dimensions": int(Xt.shape[1])}
    bundle["metadata"] = {
        "schema_version": 1, "comparison": "communicated_identity_two_axes",
        "classes": list(TARGETS), "C_grid": Cs, "selection": selection,
        "axis_selection": axis_selection, "positive_axis_relation": "affirmed",
        "semantic_raw_direction_cosine": cosine,
        "semantic_raw_direction_rank": int(np.linalg.matrix_rank(normals)),
        "pca_explained_variance": pca.explained_variance_.tolist(),
        "pca_training_rank": int(np.linalg.matrix_rank(X[train] - projection["center"])),
        "n_train": int(train.sum()), "n_val": int(val.sum()),
        "limitations": LIMITATIONS,
    }
    return bundle


def score_vectors(bundle, X):
    """Return affine logits for paired/additivity contrasts; no identity guesses.

    There is no fixed zero coordinate for unspecified/unclear descriptions. A
    numeric score is returned for any activation, but its meaning beyond reviewed
    calibration support remains a question to test, not an assigned identity.
    """
    X = _matrix(X)
    scores = {"binary_coordinate": transform_view(bundle, X, "binary_only")[:, 0],
              "binary_logit": probes.decision(bundle["binary_probe"], X)[:, 0]}
    binary = bundle["binary_probe"]
    if "s_center" in binary and "s_scale" in binary:
        scale = float(binary["s_scale"])
        if not np.isfinite(scale) or abs(scale) <= np.finfo(float).eps:
            raise ValueError("Binary anchor scale is degenerate")
        scores["s"] = probes.binary_score(binary, X)
    axis_values = _axis_values(bundle, X)
    scores.update({f"axis_{axis}_logit": axis_values[:, i] for i, axis in enumerate(AXES)})
    scores["axis_difference_logit"] = axis_values[:, 1] - axis_values[:, 0]
    for view in VIEWS:
        p = bundle["models"][view]
        logits = probes.decision(p, transform_view(bundle, X, view))
        if logits.shape[1] != len(TARGETS):
            raise ValueError("All seven target logits are required for this comparison")
        scores.update({f"repr_{view}_logit_{label}": logits[:, i]
                       for i, label in enumerate(p["classes"])})
    result = pd.DataFrame(scores)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Frozen model produced nonfinite scores")
    return result


def _reports(part, task, view, selected, y, predicted, probabilities, classes):
    classes = np.asarray(classes)
    # sklearn's log_loss uses lexical class order even when labels is supplied.
    # Oriented axis probes intentionally store [excluded, affirmed], so align
    # the probability columns explicitly instead of trusting argument order.
    lexical_order = np.argsort(classes)
    groups = [("all", "all", np.ones(len(selected), dtype=bool))]
    groups.extend(("family", family, selected["family"].to_numpy() == family)
                  for family in sorted(set(selected["family"])))
    # Class-wise results expose specific failures obscured by aggregate accuracy.
    groups.extend(("target", label, y == label) for label in sorted(set(y)))
    rows = []
    for grouping, group, mask in groups:
        row = {"split": part, "task": task, "view": view, "grouping": grouping, "group": group,
                     "n": int(mask.sum()), "accuracy": float(accuracy_score(y[mask], predicted[mask])),
                     "macro_f1": float(f1_score(y[mask], predicted[mask], labels=classes, average="macro", zero_division=0)),
                     "log_loss": float(log_loss(y[mask], probabilities[mask][:, lexical_order], labels=classes[lexical_order]))}
        if task == "axis_relation":
            row["affirmed_auroc"] = (float(roc_auc_score(y[mask] == "affirmed", probabilities[mask, list(classes).index("affirmed")]))
                                    if len(set(y[mask])) == 2 else None)
        rows.append(row)
    return rows


def evaluate(bundle, cal, X, part):
    """Report target recovery and known-relation diagnostics at the frozen site."""
    if part not in ("train", "val", "test"):
        raise ValueError("part must be train, val, or test")
    X = _matrix(X)
    _validate_rows(cal, X, (part,))
    mask = cal["split"].to_numpy() == part
    selected, states = cal.loc[mask].reset_index(drop=True), X[mask]
    reports, predictions = [], []
    for view in VIEWS:
        p = bundle["models"][view]
        probabilities = probes.predict_proba(p, transform_view(bundle, states, view))
        predicted = p["classes"][probabilities.argmax(axis=1)]
        y = selected["target"].to_numpy()
        base = selected[list(REQUIRED)].copy()
        base["task"], base["view"] = "identity_target", view
        base["prediction"], base["correct"], base["evaluable"] = predicted, predicted == y, True
        predictions.append(base)
        reports.extend(_reports(part, "identity_target", view, selected, y, predicted, probabilities, p["classes"]))
    for axis in AXES:
        p = bundle["axes"][axis]
        known = selected[f"{axis}_relation"].isin(KNOWN_RELATIONS).to_numpy()
        # Keep original unspecified/unclear annotations and unscored rows visible.
        probabilities = probes.predict_proba(p, states)
        predicted = p["classes"][probabilities.argmax(axis=1)]
        y = selected[f"{axis}_relation"].to_numpy()
        base = selected[list(REQUIRED)].copy()
        base["task"], base["view"] = "axis_relation", axis
        base["prediction"], base["evaluable"] = predicted, known
        base["correct"] = pd.array([bool(a == b) if k else pd.NA for a, b, k in zip(predicted, y, known)], dtype="boolean")
        base["axis_logit"] = probes.decision(p, states)[:, 0]
        predictions.append(base)
        if known.any():
            reports.extend(_reports(part, "axis_relation", axis, selected.loc[known], y[known], predicted[known],
                                    probabilities[known], p["classes"]))
    return pd.DataFrame(reports), pd.concat(predictions, ignore_index=True)


def arrangement_report(bundle, cal, X, part):
    """Check the specified 2x2 arrangement on known relations, never label guesses.

    A row is eligible only when both relations are explicitly affirmed/excluded.
    Unknown rows retain their scores but cannot be marked correct/incorrect or
    placed in a known quadrant as an annotation. Threshold zero is frozen with
    the axis classifier, with no threshold selection on test descriptions.
    """
    if part not in ("train", "val", "test"):
        raise ValueError("part must be train, val, or test")
    X = _matrix(X)
    _validate_rows(cal, X, (part,))
    mask = cal["split"].to_numpy() == part
    selected = cal.loc[mask].reset_index(drop=True).copy()
    values = _axis_values(bundle, X[mask])
    eligible = np.ones(len(selected), dtype=bool)
    correct = np.ones(len(selected), dtype=bool)
    for i, axis in enumerate(AXES):
        expected = selected[f"{axis}_relation"].to_numpy()
        predicted = np.where(values[:, i] > 0, "affirmed", "excluded")
        selected[f"axis_{axis}_logit"] = values[:, i]
        selected[f"predicted_{axis}_relation"] = predicted
        eligible &= np.isin(expected, KNOWN_RELATIONS)
        correct &= predicted == expected
    selected["arrangement_evaluable"] = eligible
    selected["arrangement_correct"] = pd.array([bool(c) if k else pd.NA for c, k in zip(correct, eligible)], dtype="boolean")
    rows = []
    groups = [("all", "all", np.ones(len(selected), dtype=bool))]
    for column in ("target", "family"):
        groups.extend((column, value, selected[column].to_numpy() == value) for value in sorted(set(selected[column])))
    for grouping, group, subset in groups:
        known = subset & eligible
        rows.append({"split": part, "grouping": grouping, "group": group, "n_total": int(subset.sum()),
                     "n_eligible": int(known.sum()), "n_unspecified_or_unclear": int((subset & ~eligible).sum()),
                     "joint_accuracy": float(correct[known].mean()) if known.any() else None,
                     "mean_manhood_logit": float(values[subset, 0].mean()),
                     "mean_womanhood_logit": float(values[subset, 1].mean())})
    return pd.DataFrame(rows), selected


def _bundle_files():
    return ["projection.npz", "binary.npz", *[f"axis_{axis}.npz" for axis in AXES],
            *[f"{view}.npz" for view in VIEWS]]


def save_bundle(directory, bundle):
    """Persist numeric-only archives and a manifest with immutable-file hashes."""
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError("Choose a new empty directory for frozen identity-axis models")
    directory.mkdir(parents=True, exist_ok=True)
    probes.save(directory / "projection.npz", bundle["projection"])
    probes.save(directory / "binary.npz", bundle["binary_probe"])
    for axis in AXES:
        probes.save(directory / f"axis_{axis}.npz", bundle["axes"][axis])
    for view in VIEWS:
        probes.save(directory / f"{view}.npz", bundle["models"][view])
    metadata = dict(bundle["metadata"])
    metadata["frozen_file_sha256"] = {name: R.sha256_file(directory / name) for name in _bundle_files()}
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def load_bundle(directory):
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") != 1 or metadata.get("comparison") != "communicated_identity_two_axes":
        raise ValueError("Unsupported identity-axis model schema")
    hashes = metadata.get("frozen_file_sha256", {})
    if set(hashes) != set(_bundle_files()):
        raise ValueError("Frozen identity-axis model manifest has unexpected files")
    for name, expected in hashes.items():
        if R.sha256_file(directory / name) != expected:
            raise ValueError(f"Frozen identity-axis model was modified: {name}")
    return {"metadata": metadata, "projection": probes.load(directory / "projection.npz"),
            "binary_probe": probes.load(directory / "binary.npz"),
            "axes": {axis: probes.load(directory / f"axis_{axis}.npz") for axis in AXES},
            "models": {view: probes.load(directory / f"{view}.npz") for view in VIEWS}}


def check_cache_compatibility(bundle, manifest):
    """Require the frozen model, site, and prompt used to calibrate the axes."""
    R.check_cache_compatibility(bundle, manifest)

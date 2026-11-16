"""Fits and scores the restricted linear readouts that Experiment 1 compares at one frozen measurement site.

This is the core of Experiment 1 (representation comparison: manhood and womanhood measurements fitted on
calibration statements). Activations are the model's internal numbers for a text at one layer, and a
readout is a simple linear classifier (a probe) trained on them. Three views are compared: only the binary
direction, everything except that direction, and the full state. The binary direction is the single direction in
activation space used by the original man versus woman probe; the residual is everything left after removing that direction. It takes activation matrices, calibration
tables and a saved binary probe, and writes or reads a folder of saved readouts and metadata. It does not
assign a person's identity or describe the full geometry of gender.

Names:
    VIEWS: the three representation views compared.
    LIMITATIONS: caveats stored with every saved result.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss

from averagemeout import probes
from averagemeout.data import CLASSES

VIEWS = ("binary_only", "residual", "full")
LIMITATIONS = [
    "The binary direction is one selected readout, not a complete definition of gender.",
    "These are linear readouts; their results cannot rule out nonlinear information in a scalar coordinate.",
    "The layer was selected by the original probe workflow; conclusions are conditional on that frozen site.",
    "Recoverability outside that direction does not establish independent semantic dimensions or causal use.",
    "The restricted readouts differ in capacity; stronger prediction alone does not identify a geometry.",
    "Calibration targets describe meanings in text, not identities inferred from a person's interests.",
    "Coarse nonbinary targets pool meaningful distinctions; finer labels require separate reviewed annotations.",
    "The calibration test split may already have been used for the original probe gate; this is not a new independent dataset.",
]


def sha256_file(path):
    """Takes:
        path: file to hash.
    Returns:
        Hex SHA-256 string of the file contents.
    Purpose:
        Hashes large activation files in 1 MB blocks without reading them all into memory.
    Variables:
        digest: running hash object.
        stream: open file.
        block: one chunk of bytes.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def raw_binary_direction(binary_probe):
    """Takes:
        binary_probe: saved binary probe dict with "coef" (one row) and "scale" (one value per dimension).
    Returns:
        Unit-length numpy vector, the binary direction in raw activation space.
    Purpose:
        The probe works on scaled inputs, so the raw-space direction is coef divided by scale, not coef.
        The intercept and anchor do not change it.
    Errors:
        ValueError when coef or scale have the wrong shape, are not finite or positive, or the direction has zero length; stops the run.
    Variables:
        coef: probe coefficients as floats.
        scale: per-dimension feature scale used by the probe.
        direction: coef divided by scale.
        norm: length of direction.
    """
    coef = np.asarray(binary_probe["coef"], dtype=np.float64)
    scale = np.asarray(binary_probe["scale"], dtype=np.float64)
    if coef.ndim != 2 or coef.shape[0] != 1 or scale.shape != (coef.shape[1],):
        raise ValueError("Expected a one-row binary probe and one feature scale per raw dimension")
    if not np.isfinite(coef).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Binary coefficients and positive feature scales must be finite")
    direction = coef[0] / scale
    norm = np.linalg.norm(direction)
    if not np.isfinite(norm) or norm <= np.finfo(float).eps:
        raise ValueError("The selected binary direction is degenerate")
    return direction / norm


def _matrix(X):
    """Takes:
        X: activations, array-like of shape [n_texts, hidden_size].
    Returns:
        The same values as a float64 numpy matrix.
    Purpose:
        Converts and checks an activation matrix.
    Errors:
        ValueError when it is not two-dimensional or has non-finite values; stops the run.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError("Activations must be a finite [n_texts, hidden_size] matrix")
    return X


def fit_views(X_train, binary_probe):
    """Takes:
        X_train: activations of the training texts.
        binary_probe: saved binary probe whose direction stays fixed.
    Returns:
        Dict with "center" (training mean) and "direction" (unit binary direction).
    Purpose:
        Sets the origin from training texts only and keeps the preselected direction fixed.
    Errors:
        ValueError when there are no training rows or the hidden sizes do not match; stops the run.
    """
    X_train = _matrix(X_train)
    if not len(X_train):
        raise ValueError("At least one training activation is required")
    direction = raw_binary_direction(binary_probe)
    if X_train.shape[1] != len(direction):
        raise ValueError("Activation/probe hidden sizes do not match")
    return {"center": X_train.mean(axis=0), "direction": direction}


def transform_view(projection, X, view):
    """Takes:
        projection: dict from fit_views with "center" and "direction".
        X: raw activations to transform.
        view: "binary_only", "residual" or "full".
    Returns:
        Numpy matrix: one column for binary_only, otherwise the full hidden size.
    Purpose:
        Turns raw states into one coordinate, its orthogonal residual, or the centered full state.
        Full equals residual plus binary_only times direction. Readouts fit their own scalers afterwards.
    Errors:
        ValueError when sizes do not match, the direction is not unit length, or the view is unknown; stops the run.
    Variables:
        center: training mean.
        direction: unit binary direction.
        centered: activations minus the center.
        coordinate: position of each text along the direction.
    """
    X = _matrix(X)
    center, direction = np.asarray(projection["center"]), np.asarray(projection["direction"])
    if center.shape != (X.shape[1],) or direction.shape != center.shape:
        raise ValueError("Projection and activation hidden sizes do not match")
    if not np.isclose(np.linalg.norm(direction), 1.0, atol=1e-8):
        raise ValueError("Projection direction must be unit length")
    centered = X - center
    if view == "full":
        return centered
    coordinate = centered @ direction[:, None]
    if view == "binary_only":
        return coordinate
    if view == "residual":
        return centered - coordinate * direction
    raise ValueError(f"Unknown representation view: {view}")


def attach_targets(calibration, targets=None):
    """Takes:
        calibration: calibration table with text_id, class and split columns.
        targets: optional table with text_id and target columns; None uses the original class column.
    Returns:
        Tuple (calibration copy with a target column, target labels): all four original classes when targets is None, otherwise the sorted labels present in annotated training rows.
    Purpose:
        Attaches reviewed targets by exact text_id. A blank target means unannotated, and unlisted rows stay
        unannotated, with no automatic label spreading.
    Errors:
        ValueError when the target table lacks columns, repeats a text_id, or names unknown text IDs; stops the run.
    Variables:
        cal: copy of the calibration table.
        unknown: text IDs not found in calibration.
        labels: target values present in annotated training rows.
    """
    cal = calibration.copy()
    if targets is None:
        cal["target"] = cal["class"].where(cal["class"].isin(CLASSES), "")
        return cal, list(CLASSES)
    if not {"text_id", "target"}.issubset(targets.columns):
        raise ValueError("Custom targets need text_id,target columns")
    if targets["text_id"].duplicated().any():
        raise ValueError("Custom targets contain duplicate text_id values")
    unknown = set(targets["text_id"]) - set(cal["text_id"])
    if unknown:
        raise ValueError(f"Custom targets contain {len(unknown)} unknown calibration text IDs")
    cal["target"] = cal["text_id"].map(targets.set_index("text_id")["target"]).fillna("")
    labels = sorted(set(cal.loc[(cal["split"] == "train") & (cal["target"] != ""), "target"]))
    return cal, labels


def partition(cal, part, labels):
    """Takes:
        cal: calibration table with split and target columns.
        part: split name, "train", "val" or "test".
        labels: target values seen in training.
    Returns:
        Boolean numpy mask of annotated rows in that split.
    Purpose:
        Selects annotated rows of one split and rejects target values that training never saw.
    Errors:
        ValueError for a bad split name, unseen targets, or no annotated rows; stops the run.
    Variables:
        mask: True for annotated rows of this split.
        unknown: targets in the split but not in labels.
    """
    if part not in ("train", "val", "test"):
        raise ValueError("part must be train, val, or test")
    mask = (cal["split"].to_numpy() == part) & (cal["target"].to_numpy() != "")
    unknown = set(cal.loc[mask, "target"]) - set(labels)
    if unknown:
        raise ValueError(f"{part} contains targets absent from training: {sorted(unknown)}")
    if not mask.any():
        raise ValueError(f"No annotated {part} examples")
    return mask


def fit_readouts(cal, X, binary_probe, Cs, labels=None):
    """Takes:
        cal: calibration table with split and target columns.
        X: activations, one row per calibration row.
        binary_probe: saved binary probe giving the fixed direction.
        Cs: candidate regularization strengths (C values).
        labels: target classes to use; None takes them from the training rows.
    Returns:
        Dict with "projection", "binary_probe", "models" (one readout per view) and "metadata".
    Purpose:
        Fits a fresh readout for each view on train and picks C on val only. No test data is used.
        The caller supplies the frozen layer and token site; this function does not select it.
    Errors:
        ValueError when rows and activations differ in count, fewer than two classes exist, the C grid is empty
        or not positive, or a class is missing from train or val; stops the run.
    Variables:
        c: one C value.
        y: target label of every row.
        Xt: transformed training activations.
        Xv: transformed validation activations.
        train: mask of training rows.
        val: mask of validation rows.
        projection: fixed center and direction from training rows.
        models: view name to fitted readout.
        selection: view name to chosen C, validation loss and dimensions.
        result: best_C output for one view.
        mask: row mask of a split.
    """
    X = _matrix(X)
    if len(cal) != len(X):
        raise ValueError("Calibration rows and activations do not align")
    labels = sorted(labels if labels is not None else set(cal.loc[cal["split"] == "train", "target"]) - {""})
    if len(labels) < 2:
        raise ValueError("At least two training target classes are required")
    Cs = [float(c) for c in Cs]
    if not Cs or any(not np.isfinite(c) or c <= 0 for c in Cs):
        raise ValueError("C grid must contain finite positive values")
    train, val = (partition(cal, part, labels) for part in ("train", "val"))
    for part, mask in (("train", train), ("val", val)):
        if set(cal.loc[mask, "target"]) != set(labels):
            raise ValueError(f"Every target class must appear in {part} for this comparison")
    y = cal["target"].to_numpy()
    projection = fit_views(X[train], binary_probe)
    models, selection = {}, {}
    for view in VIEWS:
        Xt, Xv = (transform_view(projection, X[mask], view) for mask in (train, val))
        result = probes.best_C(Xt, y[train], Xv, y[val], Cs)
        models[view] = result["probe"]
        selection[view] = {"C": float(result["C"]), "val_log_loss": float(result["loss"]),
                           "input_dimensions": Xt.shape[1],
                           "subspace_dimension": 1 if view == "binary_only" else X.shape[1] - (view == "residual")}
    return {"projection": projection, "binary_probe": binary_probe, "models": models,
            "metadata": {"classes": labels, "C_grid": Cs, "selection": selection,
                         "n_train": int(train.sum()), "n_val": int(val.sum()),
                         "limitations": LIMITATIONS}}


def _class_logits(p, X):
    """Takes:
        p: fitted readout dict.
        X: transformed activations.
    Returns:
        Numpy matrix with one logit (raw score before the softmax) per class.
    Purpose:
        A two-class readout stores one logit, so a zero reference column is added to give one per class.
    Variables:
        z: decision values from the readout.
    """
    z = probes.decision(p, X)
    return np.column_stack((np.zeros(len(z)), z[:, 0])) if z.shape[1] == 1 else z


def score_vectors(bundle, X):
    """Takes:
        bundle: fitted bundle from fit_readouts or load_bundle.
        X: activations of the texts to score.
    Returns:
        Table with binary_coordinate, binary_logit, optional s and repr_<view>_logit_<class> columns.
    Purpose:
        Gives linear measurements without assigning identity labels to people. Logits are returned, not
        probabilities, because logits suit interaction contrasts.
    Errors:
        ValueError when the binary anchor scale is zero or not finite; stops the run.
    Variables:
        projection: center and direction of the bundle.
        row: column name to values.
        scale: anchor scale of the binary probe.
        p: readout of one view.
        logits: per-class logits of that view.
        i: class index.
    """
    X = _matrix(X)
    projection = bundle["projection"]
    row = {"binary_coordinate": transform_view(projection, X, "binary_only")[:, 0],
           "binary_logit": probes.decision(bundle["binary_probe"], X)[:, 0]}
    if "s_center" in bundle["binary_probe"] and "s_scale" in bundle["binary_probe"]:
        scale = float(bundle["binary_probe"]["s_scale"])
        if not np.isfinite(scale) or abs(scale) <= np.finfo(float).eps:
            raise ValueError("Binary anchor scale is degenerate")
        row["s"] = probes.binary_score(bundle["binary_probe"], X)
    for view in VIEWS:
        p = bundle["models"][view]
        logits = _class_logits(p, transform_view(projection, X, view))
        row.update({f"repr_{view}_logit_{label}": logits[:, i] for i, label in enumerate(p["classes"])})
    return pd.DataFrame(row)


def evaluate(bundle, cal, X, part):
    """Takes:
        bundle: fitted bundle.
        cal: calibration table.
        X: activations, one row per calibration row.
        part: split to evaluate.
    Returns:
        Tuple (table of accuracy, macro F1 and log loss per view and group, table of per-text predictions).
    Purpose:
        Gives calibration diagnostics only. Use of held-out splits is gated by the command line.
    Variables:
        labels: target classes of the bundle.
        mask: rows of the split.
        Xpart: activations of those rows.
        selected: calibration rows of the split.
        reports: summary rows.
        predictions: per-view prediction tables.
        y: true targets.
        p: readout of one view.
        probabilities: predicted class chances.
        predicted: predicted class of each row.
        base: prediction table for this view.
        groups: (grouping, group, mask) subsets to report.
        c: column name.
        column: grouping column.
        value: group value.
        grouping: grouping name.
        group: group value.
        subset: boolean mask of the group.
    """
    labels = bundle["metadata"]["classes"]
    mask = partition(cal, part, labels)
    Xpart, selected = _matrix(X)[mask], cal.loc[mask].reset_index(drop=True)
    reports, predictions = [], []
    y = selected["target"].to_numpy()
    for view in VIEWS:
        p = bundle["models"][view]
        probabilities = probes.predict_proba(p, transform_view(bundle["projection"], Xpart, view))
        predicted = p["classes"][probabilities.argmax(axis=1)]
        base = selected[[c for c in ("text_id", "class", "target", "kind", "family", "shape") if c in selected]].copy()
        base["view"], base["prediction"], base["correct"] = view, predicted, predicted == y
        predictions.append(base)
        groups = [("all", "all", np.ones(len(selected), dtype=bool))]
        for column in ("kind", "family"):
            if column in selected:
                groups.extend((column, value, selected[column].to_numpy() == value) for value in sorted(set(selected[column])))
        for grouping, group, subset in groups:
            reports.append({"split": part, "view": view, "grouping": grouping, "group": group,
                            "n": int(subset.sum()), "accuracy": float(accuracy_score(y[subset], predicted[subset])),
                            "macro_f1": float(f1_score(y[subset], predicted[subset], labels=labels, average="macro", zero_division=0)),
                            "log_loss": float(log_loss(y[subset], probabilities[subset], labels=p["classes"]))})
    return pd.DataFrame(reports), pd.concat(predictions, ignore_index=True)


def save_bundle(directory, bundle):
    """Takes:
        directory: folder to write into; created if missing.
        bundle: fitted bundle to save.
    Returns:
        Nothing.
    Purpose:
        Saves the projection, binary probe and view readouts, plus metadata.json with a hash of each file so later changes are caught.
    Variables:
        metadata: copy of the bundle metadata with file hashes added.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    probes.save(directory / "projection.npz", bundle["projection"])
    probes.save(directory / "binary.npz", bundle["binary_probe"])
    for view in VIEWS:
        probes.save(directory / f"{view}.npz", bundle["models"][view])
    metadata = dict(bundle["metadata"])
    metadata["frozen_file_sha256"] = {name: sha256_file(directory / name)
        for name in ["projection.npz", "binary.npz", *[f"{view}.npz" for view in VIEWS]]}
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_bundle(directory):
    """Takes:
        directory: folder written by save_bundle.
    Returns:
        Bundle dict with metadata, projection, binary_probe and models.
    Purpose:
        Loads a saved bundle after checking each file against its stored hash.
    Errors:
        ValueError when a file hash differs from the stored one; stops the run.
    Variables:
        metadata: contents of metadata.json.
        name: saved file name.
        expected: stored hash of that file.
    """
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    for name, expected in metadata["frozen_file_sha256"].items():
        if sha256_file(directory / name) != expected:
            raise ValueError(f"Frozen representation model was modified: {name}")
    return {"metadata": metadata, "projection": probes.load(directory / "projection.npz"),
            "binary_probe": probes.load(directory / "binary.npz"),
            "models": {view: probes.load(directory / f"{view}.npz") for view in VIEWS}}


def check_cache_compatibility(bundle, manifest):
    """Takes:
        bundle: saved bundle with metadata.
        manifest: manifest dict of the activation cache.
    Returns:
        Nothing.
    Purpose:
        Requires the cache to use the same model, extraction site and bare prompt as calibration.
    Errors:
        ValueError when a key is missing or differs, or the cache used a different frozen probe site; stops the run.
    Variables:
        metadata: bundle metadata.
        key: manifest field being compared.
        expected_site: stored site hash, if any.
    """
    metadata = bundle["metadata"]
    for key in ("model", "layer", "position", "prompt"):
        if key not in manifest or manifest[key] != metadata[key]:
            raise ValueError(f"Activation cache does not match frozen representation models: {key}")
    expected_site = metadata.get("source_sha256", {}).get("site")
    if expected_site and manifest.get("site_sha256") != expected_site:
        raise ValueError("Activation cache used a different frozen probe site")


def paired_effects(conditions, scores):
    """Takes:
        conditions: table mapping each pair (group_id) to its I and IA texts, with speaker_name, split and text_id.
        scores: per-text measurement table with text_id and text from one frozen bundle and cache.
    Returns:
        Tuple (per-pair differences, per-speaker means, summary with equal weight per speaker).
    Purpose:
        Compares the I input and the I plus added detail (IA) input and averages effects within speakers first.
        The differences measure sensitivity to added text, not to stereotypes specifically.
    Errors:
        ValueError for missing columns, duplicate score text IDs, text IDs that do not match texts, a speaker in several splits,
        missing scores, no supported measurement columns, non-finite measurements, inconsistent pair metadata, or pairs that are
        not one I and one IA with the exact baseline and cached text; stops the run.
    Variables:
        required: columns the conditions table must have.
        missing: condition text IDs without scores.
        measurements: score columns that are supported linear measurements.
        numeric: those columns as numbers.
        indexed: scores indexed by text_id.
        metadata_columns: optional descriptive columns present in conditions.
        rows: one row per pair and measurement.
        group_id: pair id.
        group: the rows of that pair.
        column: column name.
        base: the I row.
        full: the IA row.
        name: condition name.
        prefix: baseline text plus blank line.
        record: one of the two rows.
        metadata: descriptive fields of the pair.
        measurement: measurement name.
        baseline: value for the I text.
        added: value for the IA text.
        delta: added minus baseline.
        pairs: per-pair table.
        speaker: per-speaker means.
        summary: means across speakers.
    """
    from averagemeout.data import text_id
    required = {"group_id", "speaker_name", "split", "condition", "text_id", "text"}
    if conditions.empty or not required.issubset(conditions.columns):
        raise ValueError("Paired conditions require nonempty group_id,speaker_name,split,condition,text_id,text columns")
    if not {"text_id", "text"}.issubset(scores.columns) or scores["text_id"].duplicated().any():
        raise ValueError("Scores require unique text IDs and their exact cache texts")
    if conditions["text"].map(text_id).tolist() != conditions["text_id"].tolist():
        raise ValueError("Paired-condition text IDs do not match their exact texts")
    if scores["text"].map(text_id).tolist() != scores["text_id"].tolist():
        raise ValueError("Score text IDs do not match their exact cache texts")
    if (conditions.groupby("speaker_name")["split"].nunique() != 1).any():
        raise ValueError("A speaker appears in multiple splits")
    missing = set(conditions["text_id"]) - set(scores["text_id"])
    if missing:
        raise ValueError(f"Missing cached states/readouts for {len(missing)} condition texts")
    measurements = [column for column in scores if column in ("binary_coordinate", "binary_logit", "s",
                    "axis_manhood_logit", "axis_womanhood_logit", "axis_difference_logit")
                    or (column.startswith("repr_") and "_logit_" in column)]
    if not measurements:
        raise ValueError("No supported affine representation measurements in scores")
    numeric = scores[measurements].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("All affine measurements must be finite")
    indexed = scores.set_index("text_id").copy()
    indexed[measurements] = numeric.set_index(scores["text_id"])
    metadata_columns = [column for column in ("sheet_row", "detail_cluster", "identity_text_type", "detail_text_type")
                        if column in conditions]
    rows = []
    for group_id, group in conditions.groupby("group_id", sort=False):
        if len(group) != 2 or set(group["condition"]) != {"I", "IA"}:
            raise ValueError(f"Pair {group_id} must have exactly one I and one IA condition")
        for column in ("speaker_name", "split", *metadata_columns):
            if group[column].nunique(dropna=False) != 1:
                raise ValueError(f"Pair {group_id} has inconsistent {column} metadata")
        base, full = (group.loc[group["condition"] == name].iloc[0] for name in ("I", "IA"))
        prefix = base["text"] + "\n\n"
        if not base["text"] or not full["text"].startswith(prefix) or not full["text"][len(prefix):].strip():
            raise ValueError(f"Pair {group_id} does not preserve its exact identity baseline plus a nonempty detail")
        for record in (base, full):
            if indexed.loc[record["text_id"], "text"] != record["text"]:
                raise ValueError(f"Pair {group_id} differs from the exact cached text")
        metadata = {"group_id": group_id, "speaker_name": base["speaker_name"], "split": base["split"],
                    "I_text_id": base["text_id"], "IA_text_id": full["text_id"],
                    **{column: base[column] for column in metadata_columns}}
        for measurement in measurements:
            baseline = float(indexed.loc[base["text_id"], measurement])
            added = float(indexed.loc[full["text_id"], measurement])
            delta = added - baseline
            rows.append(metadata | {"measurement": measurement, "baseline_value": baseline,
                                    "full_value": added, "delta": delta, "abs_delta": abs(delta)})
    pairs = pd.DataFrame(rows)
    speaker = pairs.groupby(["split", "speaker_name", "measurement"], sort=False).agg(
        n_pairs=("group_id", "size"), mean_delta=("delta", "mean"), mean_abs_delta=("abs_delta", "mean")).reset_index()
    summary = speaker.groupby(["split", "measurement"], sort=False).agg(
        n_speakers=("speaker_name", "size"), n_pairs=("n_pairs", "sum"),
        mean_delta=("mean_delta", "mean"), mean_abs_delta=("mean_abs_delta", "mean")).reset_index()
    summary["aggregation"] = "equal speaker weight after within-speaker mean"
    return pairs, speaker, summary

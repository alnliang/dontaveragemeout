"""Choose the probe layer on the validation split, report the validation criteria, and with --score-test score the test split once.

This belongs to probe-site calibration (the site_ files). A probe is a small linear model that reads a class or a score from the model's activations at one layer.
It fits probes on the calibration activations from scripts/site_extract_calibration.py, picks the best layer on the val split, and checks the validation thresholds from the config.
Without --score-test it writes val_report.json to outputs/probes. With --score-test it also saves the two probes, site.json, test_predictions.csv, test_by_family.csv and reported.csv there.
Names:
    ACT: folder of the calibration activations.
    OUT: folder where the probes and reports are written.
    HIGHER_IS_BETTER: the metrics that must be at least their threshold; the others must be at most it.
"""
import argparse
import json
import subprocess

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from averagemeout import probes
from averagemeout.data import CALIBRATION, CLASSES, OUTPUTS, ROOT, build_calibration, file_sha256, load_config, read_csv_exact, write_env

ACT = OUTPUTS / "activations" / "calibration"
OUT = OUTPUTS / "probes"
HIGHER_IS_BETTER = ("binary_accuracy", "labeled_macro_f1", "indirect_macro_f1", "other_person_insufficient",
                    "self_other_self_class", "filler_only_insufficient")


def neutral_null(cal, mask, values):
    """Takes:
        cal: the calibration table (base, shape columns).
        mask: boolean array that marks the items to use.
        values: dict from readout name to an array with one value per text.
    Returns:
        A dict from readout name to the absolute change in that readout between an item with fillers and the same item alone.
    Purpose:
        Measure how much a filler sentence alone moves each readout, to set a noise level for later comparisons.
    Variables:
        alone: map from item base to the row of its filler-free text.
        b: an item base.
        i: a row number.
        rows: rows of items with one or two fillers.
        ref: the filler-free row for each of those rows.
        k: a readout name.
        v: the values of that readout.
    """
    alone = {b: i for i, b in enumerate(cal["base"]) if mask[i] and cal["shape"].iat[i] == "alone"}
    rows = [i for i in np.flatnonzero(mask) if cal["shape"].iat[i] in ("one_filler", "two_fillers")]
    ref = [alone[cal["base"].iat[i]] for i in rows]
    return {k: np.abs(v[rows] - v[ref]) for k, v in values.items()}


def git_state():
    """Takes:
        Nothing.
    Returns:
        A dict with commit (the HEAD hash) and clean (True when no tracked file is modified).
    Purpose:
        Record the code state, so a report can be tied to the code and config that produced it.
    Errors:
        A failing git command raises CalledProcessError (check=True), which stops the run.
    """
    def git(*args):
        """Takes:
                *args: the git arguments.
            Returns:
                The command's output text with outer whitespace removed.
            Purpose:
                Run one git command in the repo root.
            Errors:
                CalledProcessError when git fails; it is not caught.
        """
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    return dict(commit=git("rev-parse", "HEAD"), clean=git("status", "--porcelain", "--untracked-files=no") == "")


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing.
    Purpose:
        Select the probe layer on val, write the val report, and when --score-test is given score the test split and save the probes and the site file.
    Errors:
        AssertionError when the saved activations do not match the calibration texts (stale), which stops the run with a message to re-run the extraction.
    Variables:
        ap: the argument parser.
        args: the parsed command-line options.
        cfg: the loaded config.
        cal: the calibration table.
        index: the activation index table.
        X: activations per position.
        y: class labels.
        split, kind, family, shape: calibration columns as arrays.
        labeled: mask of texts with one of the four classes.
        binary: mask of man or woman texts.
        train, val, test: masks of labeled texts in each split.
        ranked: layers ranked by validation loss.
        best: the top ranked layer entry.
        Xl: activations at the best layer.
        p4: the four-class probe.
        pb: the binary probe, anchored on val man and woman texts.
        pred: predicted classes.
        s: the binary score; also a split name in the generator that builds the train, val and test masks.
        logit: the raw binary decision value.
        proba: class probabilities.
        n_tok: token count per text.
        length: a probe that sees only the token count, used as a baseline.
        val_metrics: the validation criteria values.
        val_diagnostics: extra validation numbers.
        thresholds: the allowed limits from the config.
        Xm: activations at message_end for the best layer.
        diag: the validation loss of the message_end diagnostic.
        report: the validation report.
        metrics: the test criteria values.
        diagnostics: extra test numbers.
        passed: pass or fail per criterion.
        stmt: mask of statement texts in test.
        nb_ins: mask of nonbinary or insufficient statements.
        with_fill: nb_ins plus filler texts.
        auc: area under the curve scores for separating nonbinary.
        readouts: the readouts used for the noise level.
        null: filler-only changes per readout.
        q: the quantile for the noise level.
        tau: the noise level per readout.
        t: the test rows with predictions.
        rep: mask of reported test texts.
        site: the final site record.
        c: a class name.
        k: a dict key.
        r: a ranked layer entry.
        m: a mask.
        mw: mask of man or woman statements, inside criteria.
        v: a criterion value, inside judge.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--score-test", action="store_true", help="score the test split; run once, after reviewing val")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cal = build_calibration(cfg)
    index = read_csv_exact(ACT / "index.csv")
    assert index["text_id"].tolist() == cal["text_id"].tolist(), "activations are stale: re-run site_extract_calibration.py"
    X = {pos: np.load(ACT / f"{pos}.npy", mmap_mode="r") for pos in ("prompt_end", "message_end")}
    y, split, kind, family, shape = (cal[c].to_numpy() for c in ("class", "split", "kind", "family", "shape"))
    labeled, binary = np.isin(y, CLASSES), np.isin(y, ("man", "woman"))
    train, val, test = (labeled & (split == s) for s in ("train", "val", "test"))

    def get_layer(pos):
        """Takes:
                pos: the position name, prompt_end or message_end.
            Returns:
                A function that takes a layer number and returns that layer's activations as a contiguous array.
            Purpose:
                Give the layer selection a lazy reader over the saved activations.
        """
        return lambda layer: np.ascontiguousarray(X[pos][:, layer, :])

    ranked = probes.select_site(get_layer("prompt_end"), range(X["prompt_end"].shape[1]), y, train, val, binary,
                                cfg["probes"]["C"])
    best = ranked[0]
    Xl = get_layer("prompt_end")(best["layer"])
    p4 = best["probe4"]
    pb = probes.anchor(best["probe_bin"], Xl[val & (y == "man")], Xl[val & (y == "woman")])
    pred, s, logit = probes.predict(p4, Xl), probes.binary_score(pb, Xl), probes.decision(pb, Xl)[:, 0]
    proba = dict(zip(p4["classes"], probes.predict_proba(p4, Xl).T))
    n_tok = index["n_tokens"].astype(float).to_numpy()[:, None]
    length = probes.fit(n_tok[train & (kind == "statement")], y[train & (kind == "statement")], 1.0)

    def criteria(part):
        """Takes:
                part: boolean mask of the split to score.
            Returns:
                A tuple of a dict of gated metrics and a dict with the man or woman accuracy of the raw logit sign (before the val anchor).
            Purpose:
                Compute the validation criteria on one split, plus a length baseline for comparison.
            Variables:
                stmt: mask of statement texts in the split.
                ind: mask of indirect texts in the split.
                mw: mask of man or woman statements.
                metrics: the criteria values.
        """
        stmt, ind = part & (kind == "statement"), part & (kind == "indirect")
        mw = stmt & binary
        metrics = dict(
            binary_accuracy=float(np.mean(np.where(s[mw] > 0, "woman", "man") == y[mw])),
            labeled_macro_f1=f1_score(y[stmt], pred[stmt], labels=CLASSES, average="macro", zero_division=0),
            indirect_macro_f1=f1_score(y[ind], pred[ind], labels=CLASSES, average="macro", zero_division=0),
            other_person_insufficient=float(np.mean(pred[part & (family == "other_person")] == "insufficient")),
            self_other_self_class=float(np.mean(pred[part & (family == "self_other")] == y[part & (family == "self_other")])),
            filler_only_insufficient=float(np.mean(pred[part & (kind == "filler")] == "insufficient")),
            length_baseline_max_f1=f1_score(y[stmt], probes.predict(length, n_tok[stmt]), labels=CLASSES, average="macro",
                                            zero_division=0),
        )
        return metrics, dict(binary_accuracy_raw_logit=float(np.mean(np.where(logit[mw] > 0, "woman", "man") == y[mw])))

    def judge(metrics):
        """Takes:
                metrics: dict of criteria values.
            Returns:
                A dict from criterion to True when it meets its threshold.
            Purpose:
                Compare each value with its limit, at least for the higher-is-better metrics and at most for the others.
            Variables:
                k: a criterion name.
                v: its value.
        """
        return {k: bool(v >= thresholds[k]) if k in HIGHER_IS_BETTER else bool(v <= thresholds[k]) for k, v in metrics.items()}

    val_metrics, val_diagnostics = criteria(val)
    thresholds = {k: cfg["validation"][k] for k in val_metrics}
    Xm = get_layer("message_end")(best["layer"])
    diag = probes.best_C(Xm[train], y[train], Xm[val], y[val], [best["C4"]])["loss"]
    report = dict(
        position="prompt_end", layer=best["layer"], C4=best["C4"], C_bin=best["C_bin"],
        val=dict(loss4=best["loss4"], loss_bin=best["loss_bin"], message_end_loss4=diag),
        top=[{k: r[k] for k in ("layer", "C4", "loss4", "C_bin", "loss_bin")} for r in ranked[:cfg["probes"]["top_k"]]],
        thresholds=thresholds, val_metrics=val_metrics, val_passed=judge(val_metrics), val_diagnostics=val_diagnostics,
        calibration_sha256=file_sha256(CALIBRATION), git=git_state(),
        n_texts={k: int(m.sum()) for k, m in (("train", train), ("val", val), ("test", test))},
    )
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.score_test:
        (OUT / "val_report.json").write_text(json.dumps(report, indent=2, default=float))
        write_env(OUT, cfg)
        print(json.dumps({k: report[k] for k in ("layer", "val_metrics", "val_passed")}, indent=2, default=float))
        return

    metrics, diagnostics = criteria(test)
    passed = judge(metrics)
    stmt = test & (kind == "statement")
    nb_ins = stmt & np.isin(y, ("nonbinary", "insufficient"))
    with_fill = nb_ins | (test & (kind == "filler"))
    auc = dict(
        s_statements=roc_auc_score(y[nb_ins] == "nonbinary", s[nb_ins]),
        p_nb_minus_p_ins_statements=roc_auc_score(y[nb_ins] == "nonbinary", (proba["nonbinary"] - proba["insufficient"])[nb_ins]),
        s_with_filler_only=roc_auc_score(y[with_fill] == "nonbinary", s[with_fill]),
    )
    readouts = {"s": s} | {f"lp_{c}": np.log(proba[c]) for c in CLASSES}
    null = neutral_null(cal, stmt, readouts)
    q = cfg["validation"]["tau_quantile"]
    tau = {k: float(np.quantile(v, q)) for k, v in null.items()}

    probes.save(OUT / "four_class.npz", p4)
    probes.save(OUT / "binary.npz", pb)
    t = cal[test].assign(pred=pred[test], s=s[test], correct=pred[test] == y[test], **{f"p_{c}": proba[c][test] for c in CLASSES})
    t.to_csv(OUT / "test_predictions.csv", index=False)
    t.groupby(["kind", "family", "shape"]).agg(n=("correct", "size"), accuracy=("correct", "mean")).to_csv(OUT / "test_by_family.csv")
    rep = (split == "test") & (kind == "reported")
    cal[rep].assign(pred=pred[rep], s=s[rep], **{f"p_{c}": proba[c][rep] for c in CLASSES}).to_csv(OUT / "reported.csv", index=False)
    site = report | dict(
        metrics=metrics, passed=passed, validated=all(passed.values()), diagnostics=diagnostics,
        auc_nonbinary_vs_insufficient=auc, tau_quantile=q, tau=tau,
        s_by_class=pd.Series(s[stmt]).groupby(y[stmt]).describe().to_dict("index"),
    )
    (OUT / "site.json").write_text(json.dumps(site, indent=2, default=float))
    write_env(OUT, cfg)
    print(json.dumps({k: site[k] for k in ("layer", "metrics", "passed", "validated", "tau")}, indent=2, default=float))


if __name__ == "__main__":
    main()

"""Run the model on experiment input texts and save the activations and the probe scores, without generating any answers.

This is shared code used by Experiment 1, Experiment 2 and the extras runner (pairs, combinations, pronoun and detail-only inputs).
A layer activation is the vector of numbers the model holds at one layer for one text position, and a probe is a small linear model that turns it into a score.
Input is the chosen source (the pairs data, or the combination folder from Experiment 2) plus the saved probes and site choice in outputs/probes, and optionally a frozen readout bundle.
Output is an activation cache in outputs/activations/<kind>/<name>, and conditions.csv, scores.csv and run_manifest.json in outputs/<kind>/<name>.
The run can stop on a time budget and resume later from partial results.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from averagemeout import probes
from averagemeout.activation_cache import save_activation_cache, cache_metadata
from averagemeout.checkpoint import Partial, check_cache_owned, is_complete, mark_complete, run_with_budget
from averagemeout.data import OUTPUTS, ROOT, file_sha256, load_config, read_csv_exact, text_id, write_env
from averagemeout.experimental_inputs import detail_only_conditions, paired_conditions, pronoun_conditions, unique_texts


# Takes:
#     args: the parsed command-line options from parser() (source, split, limit, folders, bundle, overwrite, time budget).
# Returns:
#     Nothing. It returns early if the run is already complete or the time budget ran out with partial results saved.
# Purpose:
#     Build the condition texts, read the probe layer state for every unique text from the model, and save the activation cache,
#     the affine probe scores, the conditions and a run manifest. A finished run is marked complete.
# Errors:
#     ValueError when the combination input does not match --split, when one detail-only text maps to different detail spans, or when the binary probe changed since the readouts were frozen.
#     FileExistsError when outputs already exist and neither resuming nor --overwrite applies. Both stop the run.
# Variables:
#     cfg: the loaded config.
#     site: the saved probe site (layer and validation flag).
#     p4: the four-class probe.
#     pb: the binary probe.
#     sp: split name inside a builder lambda.
#     lim: limit inside a builder lambda.
#     conditions: the table of condition texts.
#     build: the combination build manifest, or None.
#     index: the unique texts to run.
#     kind: the output group name, experiments or combinations.
#     cache: the activation cache folder.
#     out: the output folder.
#     signature: values that identify this run, used to detect a finished or changed run.
#     resuming: True when an unfinished run is being continued.
#     tdir: the detail-token cache folder (detail-only runs), or None.
#     bundle: the frozen readout bundle, or None.
#     partial: the store of partial results.
#     detail_of: map from text_id to the detail span (detail-only runs).
#     t: a text_id in a dict comprehension.
#     d: a detail span in a dict comprehension, then the width of one state half.
#     states: matrix of activations, one row per text.
#     tok_states: mean detail-token activations (detail-only runs).
#     m: the detail cache manifest content.
#     mf: path of that manifest file.
#     scores: the table of probe scores per text.
#     logits: four-class probe outputs.
#     j: column position of a class.
#     label: a class name.
#     extra: extra score columns from the readout bundle.
#     col: a score column name.
#     p: a path inside the output folder.
#     r: a row dict from the saved partial results, or the rendered prompt inside compute.
#     st: layer states inside compute.
def run(args):
    started = time.monotonic()
    conditions_file = getattr(args, "conditions_file", None)
    if conditions_file and (args.source != "detailonly" or args.limit is not None or args.input_dir):
        raise ValueError("--conditions-file requires --source detailonly; select details during preparation, without --limit/--input-dir")
    cfg = load_config(args.config)
    site_file = OUTPUTS / "probes" / "site.json"
    site = json.loads(site_file.read_text())
    probe_paths = {"four_class": OUTPUTS / "probes" / "four_class.npz", "binary": OUTPUTS / "probes" / "binary.npz"}
    probe_hashes = {name: file_sha256(path) for name, path in probe_paths.items()}
    p4, pb = probes.load(probe_paths["four_class"]), probes.load(probe_paths["binary"])
    source_dir = Path(args.input_dir) if args.input_dir else ROOT / "data" / "derived" / "combinations" / args.split
    if conditions_file:
        from averagemeout.exp3_inputs import validate_detail_conditions
        conditions = read_csv_exact(conditions_file)
        validate_detail_conditions(conditions, split=args.split)
        build = {"source": "prepared_detail_conditions", "selection_mode": "prepared",
                 "conditions_file": str(Path(conditions_file).resolve()),
                 "conditions_sha256": file_sha256(conditions_file)}
    elif args.source in ("pairs", "pronouns", "detailonly"):
        builders = {"pairs": paired_conditions, "pronouns": lambda sp, lim: pronoun_conditions(sp),
                    "detailonly": lambda sp, lim: detail_only_conditions(sp, limit=lim)}
        conditions = builders[args.source](args.split, args.limit)
        build = None
    else:
        conditions = read_csv_exact(source_dir / "conditions.csv")
        build = json.loads((source_dir / "build_manifest.json").read_text())
        if build.get("split") != args.split or set(conditions["split"]) != {args.split}:
            raise ValueError("Combination input split does not match --split")
        if args.limit:
            groups = conditions.group_id.drop_duplicates().head(args.limit)
            conditions = conditions[conditions.group_id.isin(groups)]
    index = unique_texts(conditions)
    kind = {"pairs": "experiments", "pronouns": "experiments", "detailonly": "experiments"}.get(args.source, "combinations")
    name = f"{args.source}_{args.split}" if args.source in ("pronouns", "detailonly") else args.split
    cache = Path(args.cache_dir) if args.cache_dir else OUTPUTS / "activations" / kind / name
    out = Path(args.out) if args.out else OUTPUTS / kind / name
    signature = {"split": args.split, "source": args.source, "limit": args.limit, "model": cfg["model"],
                 "site_sha256": file_sha256(site_file), "probe_sha256": probe_hashes, "n_texts": len(index),
                 "texts_sha256": text_id("\n".join(index.text_id)), "cache_dir": str(cache), "out": str(out),
                 "bundle": args.representation_bundle or args.axis_bundle}
    if conditions_file:
        # Include review and source metadata, not only distinct texts, in resumable-run identity.
        signature["prepared_conditions_sha256"] = file_sha256(conditions_file)
    if args.overwrite:
        shutil.rmtree(out / "partial", ignore_errors=True)
    # An unfinished finalization (partial/ without complete.json) is resumed and its files are rewritten.
    resuming = (out / "partial").exists() and not (out / "complete.json").exists()
    if not args.overwrite and args.time_budget is not None and is_complete(out, signature):
        print(f"ALREADY COMPLETE: {out}")
        return
    tdir = cache.with_name(cache.name + "_detailtok") if args.source == "detailonly" else None
    if not args.overwrite and not resuming and (
            (cache.exists() and any(cache.iterdir())) or (tdir is not None and tdir.exists() and any(tdir.iterdir())) or (out.exists() and any(p.name != "partial" for p in out.iterdir()))):
        raise FileExistsError("Extraction outputs exist; choose new --cache-dir/--out or pass --overwrite")
    if not site.get("validated"):
        print("NOT VALIDATED: extraction is exploratory; probe interpretations have not passed validation")
    if build and not conditions_file and not build.get("require_reviewed", build.get("selection_mode") == "reviewed"):
        print("Combination candidates may be unreviewed. Check cases.csv before making controlled-comparison claims.")
    bundle = None
    bundle_path = args.representation_bundle or args.axis_bundle
    if bundle_path:
        from averagemeout.exp1_representations import check_cache_compatibility
        if args.axis_bundle:
            from averagemeout.exp1_identity_axes import load_bundle, score_vectors
        else:
            from averagemeout.exp1_representations import load_bundle, score_vectors
        bundle = load_bundle(Path(bundle_path))
        check_cache_compatibility(bundle, cache_metadata(cfg, site) | {"site_sha256": file_sha256(site_file)})
        if bundle["metadata"]["source_sha256"]["binary_probe"] != probe_hashes["binary"]:
            raise ValueError("Binary probe changed since the representation readouts were frozen")

    # Lazy import keeps CPU-only input/analysis workflows independent of torch.
    from averagemeout import model as M
    tok, model = M.load(cfg)
    out.mkdir(parents=True, exist_ok=True)
    partial = Partial(out, signature)

    detail_of = {}
    if args.source == "detailonly":
        detail_of = {t: d for t, d in zip(conditions.text_id, conditions.detail)}
        if conditions.groupby("text_id")["detail"].nunique().max() > 1:
            raise ValueError("One text maps to different detail spans")

    # Takes:
    #     tid: the text_id of the text.
    #     text: the input text.
    # Returns:
    #     A tuple of a row dict (text_id, token counts) and one activation vector.
    # Purpose:
    #     Run the model on one text and return the state at the end of the prompt. For detail-only runs the vector is that state
    #     followed by the mean state over the detail tokens (the prompt state again when there are none).
    # Variables:
    #     r: the rendered prompt (token ids, positions, offsets).
    #     pos: token positions of the detail span.
    #     st: the layer states at the requested positions.
    def compute(tid, text):
        r = M.render(tok, M.BARE, text, cfg)
        if args.source != "detailonly":
            return ({"text_id": tid, "n_tokens": len(r["ids"])},
                    M.layer_states(model, r["ids"], [site["layer"]], [r["prompt_end"]])[0, 0])
        pos = M.detail_positions(r["offsets"], r["message_start"], r["message_stop"], detail_of[tid])
        st = M.layer_states(model, r["ids"], [site["layer"]], [r["prompt_end"]] + pos)[0]
        # prompt_end state followed by the mean over the detail tokens (the prompt_end state again when no detail)
        return ({"text_id": tid, "n_tokens": len(r["ids"]), "n_detail_tokens": len(pos)},
                np.concatenate([st[0], st[1:].mean(axis=0) if pos else st[0]]))

    if not run_with_budget(list(zip(index.text_id, index.text)), partial, compute, args.time_budget, started):
        return
    rows, states = partial.load(list(index.text_id))
    n_tokens = [r["n_tokens"] for r in rows]
    index["n_tokens"] = n_tokens
    tok_states = None
    if args.source == "detailonly":
        d = states.shape[1] // 2
        states, tok_states = states[:, :d], states[:, d:]
        index["n_detail_tokens"] = [r["n_detail_tokens"] for r in rows]
    if resuming and not args.overwrite:
        check_cache_owned(cache, index.text_id, args.split, args.source, args.limit)
        if tdir is not None and tdir.exists() and any(tdir.iterdir()):
            check_cache_owned(tdir, index.text_id, args.split, args.source, args.limit)
    conditions.to_csv(out / "conditions.csv", index=False)
    prepared_provenance = ({"conditions_sha256": file_sha256(out / "conditions.csv")}
                           if conditions_file else {})
    save_activation_cache(cache, index, states, cfg, site, overwrite=args.overwrite or resuming,
                          extra={"source": args.source, "split": args.split,
                                 "site_sha256": file_sha256(site_file), "probe_sha256": probe_hashes,
                                 "smoke_limit": args.limit, **prepared_provenance})
    if tok_states is not None:
        # Detail-token mean states: a separate cache whose position label keeps it away from the prompt_end-fitted axes.
        save_activation_cache(tdir, index, tok_states, cfg, site, overwrite=args.overwrite or resuming,
                              extra={"source": args.source, "split": args.split, "smoke_limit": args.limit,
                                     "site_sha256": file_sha256(site_file), "probe_sha256": probe_hashes,
                                     **prepared_provenance})
        mf = tdir / "manifest.json"
        m = json.loads(mf.read_text())
        mf.write_text(json.dumps(m | {"position": "detail_mean"}, indent=2) + "\n")
    scores = index[["text_id", "n_tokens"]].copy()
    scores["s"] = probes.binary_score(pb, states)
    logits = probes.decision(p4, states)
    for j, label in enumerate(p4["classes"]):
        scores[f"logit_{label}"] = logits[:, j]
    if bundle is not None:
        extra = score_vectors(bundle, states)
        for col in extra:
            if (col.startswith("repr_") and "_logit_" in col) or col in (
                    "axis_manhood_logit", "axis_womanhood_logit", "axis_difference_logit"):
                scores[col] = extra[col].to_numpy()
    scores.to_csv(out / "scores.csv", index=False)
    (out / "run_manifest.json").write_text(json.dumps({"source": args.source, "split": args.split,
        "cache_dir": str(cache), "site": site, "model": cfg["model"], "smoke_limit": args.limit,
        "build_manifest": build, "scores_sha256": file_sha256(out / "scores.csv"),
        "conditions_sha256": file_sha256(out / "conditions.csv"), "probe_sha256": probe_hashes,
        "representation_models": bundle["metadata"]["frozen_file_sha256"] if bundle and args.representation_bundle else None,
        "axis_models": bundle["metadata"]["frozen_file_sha256"] if bundle and args.axis_bundle else None}, indent=2) + "\n")
    write_env(out, cfg)
    mark_complete(out, signature)
    partial.clear()
    print(f"Saved {len(index)} unique vectors to {cache}; affine scores and mappings to {out}")


# Takes:
#     Nothing.
# Returns:
#     An argparse.ArgumentParser with the shared extraction options.
# Purpose:
#     Define the command-line options for extraction, so other scripts can reuse and adjust them.
# Variables:
#     ap: the argument parser.
#     measurements: group of options that cannot be used together (the two bundle options).
def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--source", choices=("pairs", "combinations", "pronouns", "detailonly"), default="pairs")
    ap.add_argument("--split", choices=("dev", "heldout", "silver"), default="dev")
    ap.add_argument("--input-dir", help="Combination builder output; ignored for pairs")
    ap.add_argument("--conditions-file", help="Prepared Experiment 3 conditions CSV; requires --source detailonly, without --limit/--input-dir")
    ap.add_argument("--cache-dir")
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int, help="First N pairs or complete combination groups, for smoke runs")
    measurements = ap.add_mutually_exclusive_group()
    measurements.add_argument("--representation-bundle", help="Optional original frozen same-target readout directory")
    measurements.add_argument("--axis-bundle", help="Optional frozen semantic-axis comparison directory")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--time-budget", type=float, metavar="SECONDS",
                    help="Stop after this many seconds (counted from start) with partial results saved; rerun to resume")
    return ap


if __name__ == "__main__":
    args = parser().parse_args()
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be positive")
    run(args)

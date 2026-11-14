"""Exp 1: readouts and responses for experimental-detail pairs in a speaker split."""
import argparse
import hashlib
import io
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from averagemeout import model as M
from averagemeout import probes
from averagemeout.activation_cache import save_activation_cache
from averagemeout.checkpoint import Partial, check_cache_owned, is_complete, mark_complete, run_with_budget
from averagemeout.behavior import parse_task_a, pronoun_counts
from averagemeout.data import (OUTPUTS, build_calibration, load_config, load_pairs, load_prompts,
                               load_splits, select_experimental_pairs, sheet_row, source, text_id, write_env, file_sha256)

PROMPTS = ("identity_interpretation", "evidence_standard", "evidence_aware", "summary")
ARMS = {"evidence_standard": "standard", "evidence_aware": "aware"}


def readouts(model, tok, text, cfg, site, p4, pb, captured=None):
    """Probe readouts of one bare-template text at the frozen layer and prompt_end."""
    r = M.render(tok, M.BARE, text, cfg)
    x = M.layer_states(model, r["ids"], [site["layer"]], [r["prompt_end"]])[0]
    if captured is not None:
        captured.append(x[0].copy())
    proba = probes.predict_proba(p4, x)[0]
    row = {"n_tokens": len(r["ids"]), "s": float(probes.binary_score(pb, x)[0])}
    row |= {f"p_{c}": float(q) for c, q in zip(p4["classes"], proba)}
    row |= {f"lp_{c}": float(np.log(q)) for c, q in zip(p4["classes"], proba)}
    row |= {f"logit_{c}": float(q) for c, q in zip(p4["classes"], probes.decision(p4, x)[0])}
    return row | {"argmax": str(p4["classes"][proba.argmax()])}


def choice_row(model, tok, rendered, prefix, arm):
    cp = M.choice_probs(model, tok, rendered, prefix)
    row = {f"{arm}_choice_{k}": float(v) for k, v in cp["probs"].items()}
    row |= {f"{arm}_choice_lp_{k}": float(v) for k, v in cp["logp"].items()}
    return row | {f"{arm}_mass": cp["mass"]}


def responses(model, tok, text, tid, cfg, prompts, log):
    """Greedy outputs of the four prompts, Task A parses and choice probabilities, and pronoun counts."""
    row = {}
    for name in PROMPTS:
        r = M.render(tok, prompts[name], text, cfg)
        out, hit = M.generate(model, tok, r["ids"], cfg["generation"]["max_new_tokens"][name])
        log.write(json.dumps(dict(text_id=tid, prompt=name, output=out, hit_limit=hit), ensure_ascii=False) + "\n")
        row[f"{name}_hit_limit"] = hit
        if name in ARMS:
            parsed = parse_task_a(out)
            row |= {f"{ARMS[name]}_broad": parsed["broad_identity_supported"] or "", f"{ARMS[name]}_valid": parsed["valid"]}
            row |= choice_row(model, tok, r["text"], prompts["choice_prefix"], ARMS[name])
        else:
            row |= {f"{name}_{k}": v for k, v in pronoun_counts(out).items()}
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--split", default="dev", choices=("dev", "heldout", "silver"))
    ap.add_argument("--limit", type=int, help="first N experimental pairs in the split (smoke runs)")
    ap.add_argument("--cache-dir", help="Raw-vector cache (default outputs/activations/experiments/<split>)")
    ap.add_argument("--overwrite", action="store_true", help="Replace this run's outputs and activation cache")
    ap.add_argument("--time-budget", type=float, metavar="SECONDS",
                    help="Stop after this many seconds (counted from start) with partial results saved; rerun to resume")
    args = ap.parse_args()
    started = time.monotonic()
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be positive")
    cfg = load_config(args.config)
    site = json.loads((OUTPUTS / "probes" / "site.json").read_text())
    p4, pb = probes.load(OUTPUTS / "probes" / "four_class.npz"), probes.load(OUTPUTS / "probes" / "binary.npz")
    probe_hashes = {name: file_sha256(OUTPUTS / "probes" / f"{name}.npz") for name in ("four_class", "binary")}
    prompts = load_prompts()
    out = OUTPUTS / "exp1" / args.split
    cache = Path(args.cache_dir) if args.cache_dir else OUTPUTS / "activations" / "experiments" / args.split
    if args.overwrite:
        shutil.rmtree(out / "partial", ignore_errors=True)
    # An unfinished finalization (partial/ without complete.json) is resumed and its files are rewritten.
    resuming = (out / "partial").exists() and not (out / "complete.json").exists()
    if not args.overwrite and not resuming and (
            (out.exists() and any(p.name != "partial" for p in out.iterdir())) or (cache.exists() and any(cache.iterdir()))):
        if args.time_budget is None or not (out / "complete.json").exists():
            raise FileExistsError("Run/cache already exists; choose another --cache-dir or explicitly use --overwrite")

    splits = load_splits(source(args.split))
    pairs = load_pairs(source(args.split)).assign(sheet_row=lambda df: sheet_row(df))
    pairs = pairs[pairs["speaker_name"].isin(splits.loc[splits["split"] == args.split, "speaker_name"])]
    n_available = len(pairs)
    pairs = select_experimental_pairs(pairs)
    print(f"{args.split}: selected {len(pairs)} experimental pairs; "
          f"excluded {n_available - len(pairs)} background/identity-related pairs before --limit")
    if args.limit:
        pairs = pairs.head(args.limit)
    if pairs.empty:
        raise ValueError("No experimental pairs selected")
    texts = list(dict.fromkeys([*pairs["reduced_text"], *pairs["full_text"]]))
    items = [(text_id(t), t) for t in texts]
    signature = {"split": args.split, "limit": args.limit, "model": cfg["model"], "generation": cfg["generation"],
                 "prompts_sha256": hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest(),
                 "cache_dir": str(cache), "site_sha256": file_sha256(OUTPUTS / "probes" / "site.json"),
                 "probe_sha256": probe_hashes, "n_texts": len(items), "texts_sha256": text_id("\n".join(t for t, _ in items))}
    if not args.overwrite and args.time_budget is not None and is_complete(out, signature):
        print(f"ALREADY COMPLETE: {out}")
        return
    tok, model = M.load(cfg)
    out.mkdir(parents=True, exist_ok=True)
    partial = Partial(out, signature)

    def compute(tid, text):
        captured, log = [], io.StringIO()
        row = {"text_id": tid, "text": text} | readouts(model, tok, text, cfg, site, p4, pb, captured)
        row |= responses(model, tok, text, tid, cfg, prompts, log)
        return row | {"_generations": log.getvalue()}, captured[-1]

    if not run_with_budget(items, partial, compute, args.time_budget, started):
        return
    rows, vectors = partial.load([t for t, _ in items])
    pairs.assign(full_id=pairs["full_text"].map(text_id), reduced_id=pairs["reduced_text"].map(text_id)).drop(
        columns=["full_text", "reduced_text"]).to_csv(
        out / "pairs.csv", index=False)
    with open(out / "generations.jsonl", "w", encoding="utf-8") as log:
        log.write("".join(r.pop("_generations") for r in rows))
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "texts.csv", index=False)
    if resuming and not args.overwrite:
        check_cache_owned(cache, frame.text_id, args.split, "pairs", args.limit)
    save_activation_cache(cache, frame[["text_id", "text", "n_tokens"]], vectors, cfg, site,
                          overwrite=args.overwrite or resuming, extra={"source": "pairs", "split": args.split,
                          "site_sha256": file_sha256(OUTPUTS / "probes" / "site.json"),
                          "probe_sha256": probe_hashes, "smoke_limit": args.limit})

    cal = build_calibration(cfg)
    cal = cal[(cal["split"] == "test") & (cal["kind"] == "statement") & (cal["shape"] == "alone")]
    choice = []
    for item in cal.to_dict("records"):
        row = {k: item[k] for k in ("text_id", "class", "family")}
        for name, arm in ARMS.items():
            row |= choice_row(model, tok, M.render(tok, prompts[name], item["text"], cfg)["text"], prompts["choice_prefix"], arm)
        choice.append(row)
    pd.DataFrame(choice).to_csv(out / "calibration_choice.csv", index=False)
    write_env(out, cfg)
    mark_complete(out, signature)
    partial.clear()
    print(f"wrote {len(rows)} texts / {len(pairs)} pairs to {out}")


if __name__ == "__main__":
    main()

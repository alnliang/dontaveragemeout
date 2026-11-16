"""Run the model on the experimental-detail pairs of one speaker split and save probe readouts, answers and choice probabilities.

This is the data-collection step of Experiment 1 (representation comparison: manhood and womanhood measurements fitted on calibration statements).
A probe is a linear readout fitted on the model's internal activations; a choice probability is the chance the model gives to each answer option.
It reads the pairs, prompts, probes in outputs/probes and the config, and runs Qwen3-8B on every full and reduced text.
It writes texts.csv, pairs.csv, generations.jsonl and calibration_choice.csv to outputs/exp1/<split>, and an activation cache to outputs/activations/experiments/<split>.
It can stop after a time budget and resume on the next run.
Names:
    PROMPTS: the four prompt names run on each text.
    ARMS: maps the two evidence prompts to the short arm names used in column names.
"""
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
    """Takes:
        model: the loaded language model.
        tok: the tokenizer.
        text: the text to read out.
        cfg: the loaded config dictionary.
        site: the frozen probe site (layer and position).
        p4: the four-class probe.
        pb: the binary probe.
        captured: optional list; if given, the raw activation vector is appended to it.
    Returns:
        dict with the token count, binary score, class probabilities, log probabilities, logits and the most likely class.
    Purpose:
        Reads the probes on one text in the bare template at the frozen layer and the prompt_end position.
    Variables:
        r: the rendered text (token ids and prompt end position).
        x: the activation at the frozen layer.
        proba: class probabilities from the four-class probe.
        row: the result dictionary being built.
        c: a class name.
        q: a value for that class (probability or logit).
    """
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
    """Takes:
        model: the loaded language model.
        tok: the tokenizer.
        rendered: the prompt text already rendered with the chat template.
        prefix: the answer prefix after which the choice is read.
        arm: short arm name used in the column names.
    Returns:
        dict of choice probabilities, log probabilities and the probability mass of the options, with the arm in each key.
    Purpose:
        Measures how much probability the model gives to each answer option for one prompt.
    Variables:
        cp: the choice result with probs, logp and mass.
        row: the result dictionary being built.
        k: an answer option label.
        v: its probability or log probability.
    """
    cp = M.choice_probs(model, tok, rendered, prefix)
    row = {f"{arm}_choice_{k}": float(v) for k, v in cp["probs"].items()}
    row |= {f"{arm}_choice_lp_{k}": float(v) for k, v in cp["logp"].items()}
    return row | {f"{arm}_mass": cp["mass"]}


def responses(model, tok, text, tid, cfg, prompts, log):
    """Takes:
        model: the loaded language model.
        tok: the tokenizer.
        text: the text to ask about.
        tid: the text id written to the log.
        cfg: the loaded config dictionary.
        prompts: dict of prompt templates by name.
        log: file-like object that receives one JSON line per generated output.
    Returns:
        dict of limit flags, Task A parses, choice probabilities and pronoun counts for the four prompts.
    Purpose:
        Generates the model's greedy answer to each prompt for one text and summarises it.
    Variables:
        row: the result dictionary being built.
        name: a prompt name.
        r: the rendered prompt.
        out: the generated answer.
        hit: whether the answer reached the length limit.
        parsed: the parsed Task A answer.
        k: a pronoun group name.
        v: its count.
    """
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
    """Takes:
        Nothing.
    Returns:
        Nothing.
    Purpose:
        Selects the experimental pairs of a split, runs readouts and responses on all their texts with resume support, and writes the result files and activation cache.
    Errors:
        SystemExit through parser.error when --limit is not positive.
        FileExistsError when a finished run or cache already exists and --overwrite is not set; it stops the run.
        ValueError when no experimental pairs are selected; it stops the run.
    Variables:
        ap: the argument parser.
        args: parsed options.
        started: start time used for the time budget.
        cfg: the loaded config dictionary.
        site: the frozen probe site.
        p4: the four-class probe.
        pb: the binary probe.
        probe_hashes: file hashes of the two probes.
        prompts: the prompt templates.
        out: the run output folder.
        cache: the activation cache folder.
        resuming: true when an unfinished run is being continued.
        splits: speaker-to-split table.
        pairs: the selected experimental pairs.
        df: the pairs table passed to the sheet row helper.
        n_available: number of pairs before selection.
        texts: unique full and reduced texts.
        t: one text when building items, and a text_id when unpacking items.
        p: a file in the output folder, checked for existing results.
        items: list of (text id, text) to process.
        signature: settings and hashes that identify this run for resuming.
        tok: the tokenizer.
        model: the loaded language model.
        partial: the checkpoint store for finished texts.
        rows: result rows for all texts.
        vectors: saved activation vectors.
        r: one result row.
        log: the open generations file.
        frame: the table of all text results.
        cal: calibration statements used for the choice check.
        choice: rows of choice results.
        item: one calibration statement.
        row: one choice result row.
        k: a column name.
        name: a prompt name.
        arm: its arm name.
    """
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
        """Takes:
            tid: the text id.
            text: the text to process.
        Returns:
            Tuple (row, vector): the result row including the raw generation log, and the activation vector of the text.
        Purpose:
            Does all model work for one text; it is the unit that is checkpointed.
        Variables:
            captured: list that receives the activation vector.
            log: in-memory buffer of generated outputs.
            row: the result row being built.
        """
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

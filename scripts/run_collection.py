"""Runs a pipeline's model requests for the notes data expansion (silver notes from transcripts) and writes its picks (passages the model chose, kept only if they appear word for word in the transcript).
P0 and P1 ask the model directly; P3 asks it to verify retrieved passages; P4 reorders P1's picks using a sentence classifier; P2 keeps spans (stretches of transcript text) chosen by several different models; P5 combines the picks of other pipelines; P6 merges P0 and P5 into the final expansion set.
Responses are cached by request id in outputs/collection/responses/<model>.jsonl, so identical requests are paid for once. Models reached through a paid web service (API models) run here on this computer; downloadable open models run on CARC, the university computing cluster (run_vllm.py).
Input: configs/expansion.yaml, transcripts and gold notes. Output: picks in outputs/collection/picks, or in the --out folder; the expansion run writes to its own folder so the scored picks are left alone (docs/data_expansion.md, section 8)."""
import argparse
from pathlib import Path

import pandas as pd

from averagemeout import collection as C
from averagemeout import llm
from averagemeout import retrieval as R
from averagemeout import transcripts as T
from averagemeout.data import OUTPUTS, load_config


def build(cfg, pipeline, alias, names, samples):
    """Takes:
        cfg: the expansion config as a dict.
        pipeline: the pipeline name.
        alias: the model's key in the config.
        names: the narrator names.
        samples: how many samples per narrator.
    Returns:
        A list of request dicts.
    Purpose:
        Builds the requests of one pipeline; P4 uses P1's requests, and P3 uses the retrieval requests once check_frozen has confirmed the prompt file is unchanged.
    Errors:
        check_frozen raises PermissionError if test narrators are asked for before the prompt file is frozen (locked, so its saved fingerprint matches the config); this stops the run.
    Variables:
        model: the config entry for this model plus its alias.
        n: a narrator name.
        s: a sample index."""
    if pipeline != "P3":
        return C.pipeline_requests(cfg, "P1" if pipeline == "P4" else pipeline, alias, names, samples)
    C.check_frozen(names, cfg["frozen_prompts_sha256"])
    model = dict(cfg["models"][alias], alias=alias)
    return [R.p3_request(n, model, s) for n in names for s in range(samples)]


def combined(cfg, args, names, out):
    """Takes:
        cfg: the expansion config as a dict.
        args: the parsed command-line arguments.
        names: the narrator names.
        out: the picks folder.
    Returns:
        Nothing.
    Purpose:
        Runs the pipelines that combine other runs. P2: collects each model's P1 samples and keeps the spans chosen by enough different models; those kept spans are the scored picks, and the rest are flagged for people to check. P5: joins the picks of other pipelines into one list, ranked by how many of them chose the same span. P6: merges P0_opus and P5 (collection.merge) into the final expansion set.
    Variables:
        p2: the P2 settings from the config.
        frames: the picks per model (P2 and P5) or per run (P6).
        alias: a model key.
        reqs: that model's requests.
        todo: requests with no cached answer.
        new: new responses.
        votes: the voted spans.
        kept: the picks to write.
        run: a run name.
        f: one run's picks.
        gated: the picks dropped because they fall outside the narrator's own speaking turns or contain a page header."""
    if args.pipeline == "P2":
        p2 = cfg["p2"]
        frames = []
        for alias in p2["models"]:
            reqs = C.pipeline_requests(cfg, "P1", alias, names, p2["samples"])
            if args.action == "run":
                if cfg["models"][alias]["provider"] != "anthropic":
                    print(f"{alias}: run on CARC with --pipeline P1 --samples {p2['samples']}")
                    continue
                todo = llm.pending(reqs, alias)
                print(f"{alias}: {len(reqs)} requests, {len(todo)} to run")
                new = llm.run_api(todo, alias, args.batch)
                print(f"  estimated cost: ${llm.cost(new, cfg['models'][alias]['usd_per_mtok']):.2f}")
            else:
                frames.append(C.picks(reqs, llm.load_responses(alias), narrator_only=args.narrator_turns_only)[0])
        if args.action == "run":
            return
        votes = C.vote(pd.concat(frames), min_models=p2["min_models"])
        votes.to_csv(out / "P2_votes.csv", index=False)
        kept = votes[votes["accepted"]]
    elif args.pipeline == "P5":
        frames = [pd.read_csv(out / f"{run}.csv").assign(model=run, sample=0) for run in (args.p5_runs or cfg["p5"]["runs"])]
        kept = C.vote(pd.concat(frames).query("narrator in @names"), min_models=1)
    else:  # P6: P0_opus and P5 merged: P5's span and P0's cluster where they found it
        frames = {run: pd.read_csv(out / f"{run}.csv") for run in cfg["p6"]["runs"]}
        frames = {run: f[f["narrator"].isin(names)] for run, f in frames.items()}
        kept = C.merge(frames, span_from=cfg["p6"]["span_from"], cluster_from=cfg["p6"]["cluster_from"])
    if args.narrator_turns_only:
        kept, gated = C.gate(kept)
        print(f"{len(gated)} picks outside the narrator's own turns or with a page header dropped")
    kept.assign(pipeline=args.pipeline).to_csv(out / f"{args.pipeline}.csv", index=False)
    print(f"{args.pipeline}: {len(kept)} picks")
    print(kept.groupby("narrator").size().to_string())


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing (the combined pipelines return early after their own output).
    Purpose:
        Reads the command line, then either runs the missing requests (action run) or builds, gates and saves the picks (action picks).
    Errors:
        Stops with SystemExit when an open model is asked to run here, since open models run on CARC.
    Variables:
        ap: the argument parser.
        cfg: the expansion config.
        names: the narrator names.
        reqs: the requests of the pipeline.
        todo: requests with no cached answer.
        new: new responses.
        row: one new response.
        done: all cached responses.
        kept: the picks that passed.
        dropped: the picks that failed a gate.
        sel: the folder with the selector's sentence scores.
        n: a narrator name.
        gated: picks dropped by the gate, then the count of dropped picks that had a verbatim span.
        out: the picks folder.
        stem: the output file name without extension.
        answered: ids of requests with a parsed answer.
        r: one response or request."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["run", "picks"])
    ap.add_argument("--pipeline", choices=["P0", "P1", "P2", "P3", "P4", "P5", "P6"], required=True)
    ap.add_argument("--model", help="a key of models in configs/expansion.yaml (not used by P2 and P5)")
    ap.add_argument("--narrators", nargs="+", default=["dev"], help="dev, test, candidates (the expansion), or names")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--batch", action="store_true", help="use the Message Batches API (half price)")
    ap.add_argument("--limit", type=int, help="run at most this many new requests")
    ap.add_argument("--p4-scorer", choices=["selector", "lr"], default="selector",
                    help="P4's classifier: the fine-tuned selector (train_selector.py) or logistic regression")
    ap.add_argument("--out", type=Path, default=OUTPUTS / "collection" / "picks",
                    help="picks folder (the expansion writes outputs/expansion/picks, leaving the scored picks alone)")
    ap.add_argument("--p5-runs", nargs="+", help="P5 only: the pipelines to union instead of configs/expansion.yaml's p5.runs "
                    "(e.g. P1_opus P3_opus P4-selector_opus while the Gemma runs are missing)")
    ap.add_argument("--narrator-turns-only", action="store_true",
                    help="picks: keep only picks inside the narrator's own turns, quoted exactly (the expansion)")
    args = ap.parse_args()
    cfg = load_config("configs/expansion.yaml")
    names = C.narrators(args.narrators)
    if args.action == "picks":
        args.out.mkdir(parents=True, exist_ok=True)
    if args.pipeline in ("P2", "P5", "P6"):
        return combined(cfg, args, names, args.out)
    reqs = build(cfg, args.pipeline, args.model, names, args.samples)
    if args.action == "run":
        if cfg["models"][args.model]["provider"] != "anthropic":
            raise SystemExit("open models run on CARC: scripts/run_vllm.py")
        todo = llm.pending(reqs, args.model)[:args.limit]
        print(f"{len(reqs)} requests, {len(todo)} to run")
        new = llm.run_api(todo, args.model, args.batch)
        for row in new:
            print(f"  {row['id']} {row['stop_reason']} out={row['usage']['output_tokens']}")
        print(f"estimated cost of this run: ${llm.cost(new, cfg['models'][args.model]['usd_per_mtok']):.2f}")
        return
    done = llm.load_responses(args.model)
    kept, dropped = C.picks(reqs, done, narrator_only=args.narrator_turns_only)
    if args.pipeline == "P3":
        kept = pd.concat([R.p3_picks(kept[kept["narrator"] == n], n) for n in names], ignore_index=True)
    elif args.pipeline == "P4":
        sel = OUTPUTS / "collection" / "selector"

        def scores(n):
            """Takes:
                n: the narrator's name.
            Returns:
                The sentence scores of that narrator as a DataFrame, or None for the logistic regression scorer.
            Purpose:
                Loads the selector's sentence scores; with the narrator-turn gate, only the narrator's own sentences compete for the top 80.
            Variables:
                sc: the sentence scores table.
                a: sentence start.
                e: sentence end."""
            if args.p4_scorer == "lr":
                return None
            sc = pd.read_csv(sel / f"{T.slug(n)}.csv")
            return sc[[C.in_narrator_turn(n, a, e) for a, e in zip(sc["start"], sc["end"])]] if args.narrator_turns_only \
                else sc
        kept = pd.concat([R.p4_picks(n, kept[kept["sample"] == 0], scores=scores(n)) for n in names], ignore_index=True)
    if args.narrator_turns_only and args.pipeline in ("P3", "P4"):  # P3 trims and P4 adds transcript sentences
        kept, gated = C.gate(kept)
        dropped = pd.concat([dropped, gated], ignore_index=True)
    out = args.out
    stem = f"P4-{args.p4_scorer}_{args.model}" if args.pipeline == "P4" else f"{args.pipeline}_{args.model}"
    kept.to_csv(out / f"{stem}.csv", index=False)
    dropped.to_csv(out / f"{stem}_dropped.csv", index=False)
    answered = {r["id"] for r in done if r.get("parsed") is not None}
    gated = int((dropped["start"] >= 0).sum()) if len(dropped) else 0
    print(f"{sum(r['id'] in answered for r in reqs)}/{len(reqs)} requests answered; {len(kept)} picks kept, "
          f"{len(dropped) - gated} dropped as not verbatim" +
          (f", {gated} outside the narrator's own turns or with a page header" if args.narrator_turns_only else ""))
    print(kept.groupby("narrator").size().to_string() if len(kept) else "no picks")
    print(dropped["quote"].head(10).to_string() if len(dropped) else "")


if __name__ == "__main__":
    main()

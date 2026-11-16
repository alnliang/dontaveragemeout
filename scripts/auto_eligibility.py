"""Judge with a language model whether each removed detail is a fair, identity-free test, for the silver pairs.

This is a step of the notes data expansion (silver notes from transcripts, docs/data_expansion.md, section 8). Action validate runs the judge on gold details that people already decided (data/annotations/detail_eligibility_dev.csv and _heldout.csv) and prints how often it agrees, listing the costly errors. Action run sends the silver pairs (data/expansion/silver_miro_assembled.csv) to the judge. Action build writes data/expansion/silver_eligibility.csv with one include or exclude decision per pair, who decided it (rule or judge), the reason and hints; identity-related clusters are excluded by rule. These are machine decisions, not reviews, so silver stays unreviewed. The judge is Claude Opus with configs/eligibility_prompt.yaml, one request per speaker chunk, and answers are cached like every other model call.

Names:
    PROMPT: path of the judge prompt file.
    OUT: path of the eligibility table written by build.
    CHUNK: number of details sent in one request.
"""
import argparse
import functools
import sys
from pathlib import Path

import pandas as pd
import yaml

from averagemeout import collection as C
from averagemeout import data as D
from averagemeout import llm
from averagemeout.data import OUTPUTS, ROOT, load_config, read_csv_exact

sys.path.insert(0, str(Path(__file__).parent))
import review_tables as RT  # noqa: E402

PROMPT = ROOT / "configs" / "eligibility_prompt.yaml"
OUT = C.EXP / "silver_eligibility.csv"
CHUNK = 60


@functools.cache
def prompt():
    """Takes:
        Nothing.
    Returns:
        dict: the parsed judge prompt file (system text and task template), loaded once and cached.
    Purpose:
        Loads the judge prompt a single time per run.
    """
    return yaml.safe_load(PROMPT.read_text(encoding="utf-8"))


def schema():
    """Takes:
        Nothing.
    Returns:
        dict: a JSON schema for the judge answer, a list of details each with id, decision (include or exclude) and reason.
    Purpose:
        Tells the model the exact shape its answer must have.
    Variables:
        item: the schema of one detail entry.
    """
    item = {"type": "object", "additionalProperties": False, "required": ["id", "decision", "reason"],
            "properties": {"id": {"type": "string"}, "decision": {"type": "string", "enum": ["include", "exclude"]},
                           "reason": {"type": "string"}}}
    return {"type": "object", "additionalProperties": False, "required": ["details"],
            "properties": {"details": {"type": "array", "items": item}}}


def requests(items, model):
    """Takes:
        items: DataFrame with columns key, speaker, identity, detail; the details to judge.
        model: dict, the model settings put into every request.
    Returns:
        list of dict: one request per speaker, identity and chunk of CHUNK details, each with a request id.
    Purpose:
        Builds the model requests that ask the judge about the details.
    Variables:
        p: the loaded prompt.
        reqs: the requests built so far.
        i: start row of the current chunk.
        r: one detail row.
        part: the rows of one speaker and identity.
    """
    p, reqs = prompt(), []
    for (speaker, identity), part in items.groupby(["speaker", "identity"], sort=True):
        for i in range(0, len(part), CHUNK):
            rows = part.iloc[i:i + CHUNK]
            details = "\n".join(f"id {r.key}: {r.detail}" for r in rows.itertuples())
            req = dict(pipeline="eligibility", narrator=speaker, group=f"{i}", sample=0, model=model, system=p["system"],
                       transcript="", task=p["task"].format(identity=identity, details=details), schema=schema())
            reqs.append(dict(req, id=C.request_id(req)))
    return reqs


def decisions(reqs, responses):
    """Takes:
        reqs: the requests that were built.
        responses: list of dict, the saved model responses.
    Returns:
        dict: detail key to (decision, reason), first answer kept.
    Purpose:
        Reads the judge answers back and matches them to the details by key.
    Variables:
        by_id: responses indexed by request id.
        out: the result mapping.
        q: one request.
        d: one answered detail.
        r: one response.
    """
    by_id = {r["id"]: r for r in responses}
    out = {}
    for q in reqs:
        for d in ((by_id.get(q["id"]) or {}).get("parsed") or {}).get("details", []):
            out.setdefault(d["id"], (d["decision"], d["reason"]))
    return out


def gold_items():
    """Takes:
        Nothing.
    Returns:
        DataFrame: the gold details with their human decision (include or exclude), split name and cluster.
    Purpose:
        Collects the details that people already decided, for checking the judge.
    Variables:
        rows: one table per split.
        d: the decision table of one split, kept to include and exclude rows.
    """
    rows = []
    for title, path in RT.ELIG.items():
        d = read_csv_exact(path)
        d = d[d["decision"].isin(["include", "exclude"])]
        rows.append(pd.DataFrame(dict(split=title, key=d["detail_id"], speaker=d["speaker_name"], identity=d["identity_text"],
                                      detail=d["detail_text"], human=d["decision"], cluster=d["detail_cluster"])))
    return pd.concat(rows, ignore_index=True)


def silver_items():
    """Takes:
        Nothing.
    Returns:
        DataFrame: one row per silver pair with key, speaker, identity, detail, cluster, kind, start and end.
    Purpose:
        Reads the silver pairs and their source table into the same shape as the gold details.
    Variables:
        p: the silver pairs table.
        src: the silver pair source table (spans and detail kind).
        s: speaker name.
        a: start of the detail span.
        b: end of the detail span.
        d: removed detail text.
    """
    p = read_csv_exact(C.EXP / "silver_miro_assembled.csv")
    src = read_csv_exact(C.EXP / "silver_pairs_source.csv")
    return pd.DataFrame(dict(key=[D.text_id(f"{s}|{a}|{b}|{d}") for s, a, b, d in
                                  zip(p["speaker_name"], src["start"], src["end"], p["removed_detail"])],
                             speaker=p["speaker_name"], identity=p["reduced_text"],
                             detail=p["removed_detail"].str.strip('"'), cluster=p["detail_cluster"],
                             kind=src["detail_kind"], start=src["start"], end=src["end"]))


def run_judge(items, cfg, batch):
    """Takes:
        items: DataFrame of details to judge.
        cfg: dict, the expansion config.
        batch: bool, use the cheaper batch API when true.
    Returns:
        list of dict: the requests, whose answers are now cached.
    Purpose:
        Sends only the requests that have no cached answer and prints the count and estimated cost.
    Variables:
        model: the Opus model settings with an alias.
        reqs: all requests.
        todo: requests still without an answer.
        new: responses just received.
    """
    model = dict(cfg["models"]["opus"], alias="opus")
    reqs = requests(items, model)
    todo = llm.pending(reqs, "opus")
    print(f"{len(reqs)} requests, {len(todo)} to run")
    new = llm.run_api(todo, "opus", batch) if todo else []
    print(f"estimated cost of this run: ${llm.cost(new, cfg['models']['opus']['usd_per_mtok']):.2f}")
    return reqs


def validate(cfg, batch):
    """Takes:
        cfg: dict, the expansion config.
        batch: bool, use the batch API when true.
    Returns:
        Nothing.
    Purpose:
        Runs the judge on gold details and prints agreement with people, per split, plus the costly errors on Dev. Nothing is written to data/annotations.
    Variables:
        items: gold details.
        reqs: judge requests.
        got: judge answers by key.
        k: detail key.
        ok: rows the judge answered.
        sp: split name.
        g: rows of one split.
        label: description of an error type.
        h: the human decision of that error type.
        j: the judge decision of that error type.
        bad: rows with that error.
        r: one error row.
    """
    items = gold_items()
    reqs = run_judge(items, cfg, batch)
    got = decisions(reqs, llm.load_responses("opus"))
    items["judge"] = items["key"].map(lambda k: got.get(k, ("", ""))[0])
    items["why"] = items["key"].map(lambda k: got.get(k, ("", ""))[1])
    ok = items[items["judge"] != ""]
    for sp, g in ok.groupby("split"):
        print(f"{sp}: {len(g)} decisions; agreement {(g['judge'] == g['human']).mean():.3f}; "
              f"judge included a person's exclude: {int(((g['human'] == 'exclude') & (g['judge'] == 'include')).sum())} of "
              f"{int((g['human'] == 'exclude').sum())}; judge excluded a person's include: "
              f"{int(((g['human'] == 'include') & (g['judge'] == 'exclude')).sum())} of {int((g['human'] == 'include').sum())}")
    ok = ok[ok["split"] == "Dev"]  # tune on Dev only; Held-out is reported above and not examined
    print(pd.crosstab(ok["human"], ok["judge"]).to_string())
    for label, h, j in (("judge INCLUDED, person excluded (the costly error)", "exclude", "include"),
                        ("judge EXCLUDED, person included (lost detail)", "include", "exclude")):
        bad = ok[(ok["human"] == h) & (ok["judge"] == j)]
        print(f"\n{label}: {len(bad)}")
        for r in bad.head(25).itertuples():
            print(f"  - {r.detail[:110]!r} [{r.why}]")


def build(cfg):
    """Takes:
        cfg: dict, the expansion config.
    Returns:
        Nothing.
    Purpose:
        Writes data/expansion/silver_eligibility.csv: identity-related clusters are excluded by rule, the rest take the judge decision.
    Variables:
        items: silver details.
        reqs: judge requests.
        got: judge answers by key.
        rows: output rows.
        r: one silver detail.
        out: the output table.
        s: the include decisions of one cluster, a lambda argument.
    """
    items = silver_items()
    reqs = requests(items, dict(cfg["models"]["opus"], alias="opus"))
    got = decisions(reqs, llm.load_responses("opus"))
    rows = []
    for r in items.itertuples():
        if r.kind == "identity_related":
            decision, why = "exclude", "identity-related cluster"
        else:
            decision, why = got.get(r.key, ("pending", "judge did not answer"))
        rows.append(dict(speaker_name=r.speaker, start=r.start, end=r.end, detail_text=r.detail, detail_cluster=r.cluster,
                         decision=decision, decided_by="rule" if r.kind == "identity_related" else "judge",
                         reason=why, hints=RT.hints(r.detail)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT.name}: {out['decision'].value_counts().to_dict()}")
    print(out.groupby("detail_cluster")["decision"].apply(lambda s: (s == "include").mean()).round(2).to_string())


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing.
    Purpose:
        Reads the action (validate, run or build) from the command line and runs it.
    Variables:
        ap: the argument parser.
        args: the parsed arguments.
        cfg: the expansion config.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["validate", "run", "build"])
    ap.add_argument("--batch", action="store_true")
    args = ap.parse_args()
    cfg = load_config("configs/expansion.yaml")
    if args.action == "validate":
        validate(cfg, args.batch)
    elif args.action == "run":
        run_judge(silver_items(), cfg, args.batch)
    else:
        build(cfg)


if __name__ == "__main__":
    main()

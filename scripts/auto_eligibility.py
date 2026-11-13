"""Automated detail-eligibility review (docs/data_expansion.md, section 8), for the silver pairs.

validate: runs the judge on the gold details people already decided (data/annotations/detail_eligibility_{dev,heldout}.csv,
          include/exclude rows) and reports how often it agrees, with the costly error (judge includes what a person
          excluded) and the missed excludes listed. Nothing is written to data/annotations.
run:      runs the judge on the silver pairs (all of silver_miro_assembled.csv).
build:    writes data/expansion/silver_eligibility.csv: per pair, an automatic decision (include / exclude), its reason
          (rule or judge), and the detail's hints. Pairs in identity-related clusters are excluded by rule; the rest
          take the judge's decision. These are machine decisions, not reviews: silver stays unreviewed.
The judge is Claude Opus with configs/eligibility_prompt.yaml, one request per speaker chunk; answers are cached like
every other model call."""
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
    return yaml.safe_load(PROMPT.read_text(encoding="utf-8"))


def schema():
    item = {"type": "object", "additionalProperties": False, "required": ["id", "decision", "reason"],
            "properties": {"id": {"type": "string"}, "decision": {"type": "string", "enum": ["include", "exclude"]},
                           "reason": {"type": "string"}}}
    return {"type": "object", "additionalProperties": False, "required": ["details"],
            "properties": {"details": {"type": "array", "items": item}}}


def requests(items, model):
    """items: DataFrame [key, speaker, identity, detail]; one request per (speaker, identity, chunk of CHUNK details)."""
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
    by_id = {r["id"]: r for r in responses}
    out = {}
    for q in reqs:
        for d in ((by_id.get(q["id"]) or {}).get("parsed") or {}).get("details", []):
            out.setdefault(d["id"], (d["decision"], d["reason"]))
    return out


def gold_items():
    rows = []
    for title, path in RT.ELIG.items():
        d = read_csv_exact(path)
        d = d[d["decision"].isin(["include", "exclude"])]
        rows.append(pd.DataFrame(dict(split=title, key=d["detail_id"], speaker=d["speaker_name"], identity=d["identity_text"],
                                      detail=d["detail_text"], human=d["decision"], cluster=d["detail_cluster"])))
    return pd.concat(rows, ignore_index=True)


def silver_items():
    p = read_csv_exact(C.EXP / "silver_miro_assembled.csv")
    src = read_csv_exact(C.EXP / "silver_pairs_source.csv")
    return pd.DataFrame(dict(key=[D.text_id(f"{s}|{a}|{b}|{d}") for s, a, b, d in
                                  zip(p["speaker_name"], src["start"], src["end"], p["removed_detail"])],
                             speaker=p["speaker_name"], identity=p["reduced_text"],
                             detail=p["removed_detail"].str.strip('"'), cluster=p["detail_cluster"],
                             kind=src["detail_kind"], start=src["start"], end=src["end"]))


def run_judge(items, cfg, batch):
    model = dict(cfg["models"]["opus"], alias="opus")
    reqs = requests(items, model)
    todo = llm.pending(reqs, "opus")
    print(f"{len(reqs)} requests, {len(todo)} to run")
    new = llm.run_api(todo, "opus", batch) if todo else []
    print(f"estimated cost of this run: ${llm.cost(new, cfg['models']['opus']['usd_per_mtok']):.2f}")
    return reqs


def validate(cfg, batch):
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

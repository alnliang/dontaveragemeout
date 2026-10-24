"""Semantic matching for evaluate_collection.py: a fixed judge decides whether picks state the same fact as notes.

run: for every picks file and sample, each note no capped pick (3x) matches strictly gets its K most similar capped
picks (sentence embeddings) as candidates; new pairs go to the judge, all decisions go to outputs/collection/judged.csv,
and each run's candidates to judge_candidates.csv (a run's semantic matches count only its own candidates).
sample --round N: writes 50 blind pairs from the current runs' candidates, not used in earlier rounds, 25 of each
judge answer (fewer of each if either answer has fewer than 25 unused pairs), to data/expansion/judge_check.csv
(round 1) or judge_check_N.csv, for a person to label (same_fact: y or n).
agree --round N: the judge's agreement with that round's labels; section 5 requires at least 90%.
"""
import argparse

import numpy as np
import pandas as pd

from averagemeout import collection as C
from averagemeout import collection_eval as E
from averagemeout import llm
from averagemeout.data import OUTPUTS, ROOT, load_config

EMBED = ("sentence-transformers/all-mpnet-base-v2", "e8c3b32edf5434bc2275fc9bab85f82640a19130")
PICKS, JUDGED = OUTPUTS / "collection" / "picks", OUTPUTS / "collection" / "judged.csv"
CANDIDATES = OUTPUTS / "collection" / "judge_candidates.csv"
def check_file(round_):
    return ROOT / "data" / "expansion" / ("judge_check.csv" if round_ == 1 else f"judge_check_{round_}.csv")
KEY = ["narrator", "start", "end", "sheet_row"]


def candidates(gold, k):
    from sentence_transformers import SentenceTransformer
    embed = SentenceTransformer(EMBED[0], revision=EMBED[1], device="cpu")
    pairs = []
    for path in sorted(p for p in PICKS.glob("*.csv") if not p.stem.endswith(("_dropped", "_votes"))):
        picks = pd.read_csv(path)
        picks = picks[picks["narrator"].isin(gold["narrator"])]
        for sample, part in picks.groupby("sample"):
            top = E.capped(part, gold, 3)
            strict = {row for _, row in E.matches(top, gold)["strict"]}
            for narrator, notes in gold[~gold["sheet_row"].isin(strict)].groupby("narrator"):
                mine = top[top["narrator"] == narrator]
                if mine.empty:
                    continue
                sims = (embed.encode(notes["note_text"].tolist(), normalize_embeddings=True)
                        @ embed.encode(mine["quote"].tolist(), normalize_embeddings=True).T)
                for (_, note), row in zip(notes.iterrows(), sims):
                    for j in np.argsort(-row)[:k]:
                        p = mine.iloc[j]
                        pairs.append(dict(run=path.stem, sample=int(sample), narrator=narrator, start=int(p["start"]),
                                          end=int(p["end"]), sheet_row=int(note["sheet_row"]), note_text=note["note_text"]))
    return pd.DataFrame(pairs, columns=["run", "sample"] + KEY + ["note_text"])


def decisions(reqs, alias):
    by_id = {r["id"]: r for r in llm.load_responses(alias)}
    rows = [dict({k: r[k] for k in KEY}, same_fact=by_id[r["id"]]["parsed"]["same_fact"])
            for r in reqs if (by_id.get(r["id"]) or {}).get("parsed")]
    return pd.DataFrame(rows, columns=KEY + ["same_fact"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["run", "sample", "agree"])
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--k", type=int, default=3, help="candidate picks per unmatched note")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--round", type=int, default=1, help="which labeled check to write or score")
    args = ap.parse_args()
    cfg = load_config("configs/expansion.yaml")
    alias = cfg["judge"]
    if args.action == "run":
        gold = C.gold()
        gold = gold[gold["narrator"].isin(C.DEV) == (args.split == "dev")]
        model = dict(cfg["models"][alias], alias=alias)
        cands = candidates(gold, args.k)
        old = pd.read_csv(CANDIDATES) if CANDIDATES.exists() else cands.iloc[:0]
        pd.concat([old[~old["narrator"].isin(gold["narrator"])], cands])[["run", "sample"] + KEY].to_csv(CANDIDATES, index=False)
        reqs = [C.judge_request(p["narrator"], p["start"], p["end"], p["sheet_row"], p["note_text"], model)
                for _, p in cands.drop_duplicates(KEY).iterrows()]
        todo = llm.pending(reqs, alias)
        print(f"{len(reqs)} candidate pairs, {len(todo)} to judge")
        new = llm.run_api(todo, alias, args.batch)
        print(f"estimated cost of this run: ${llm.cost(new, cfg['models'][alias]['usd_per_mtok']):.2f}")
        old = pd.read_csv(JUDGED) if JUDGED.exists() else pd.DataFrame(columns=KEY + ["same_fact"])
        judged = pd.concat([old, decisions(reqs, alias)]).drop_duplicates(KEY, keep="last")
        judged.to_csv(JUDGED, index=False)
        print(f"{len(judged)} judged pairs, {int(judged['same_fact'].astype(bool).sum())} same fact")
    elif args.action == "sample":
        path = check_file(args.round)
        if path.exists():
            raise SystemExit(f"{path} exists; it holds a person's labels")
        judged = pd.read_csv(JUDGED).merge(pd.read_csv(CANDIDATES)[KEY].drop_duplicates(), on=KEY)  # current runs only
        used = pd.concat([pd.read_csv(check_file(r))[KEY] for r in range(1, args.round)], ignore_index=True) \
            if args.round > 1 else pd.DataFrame(columns=KEY)
        judged = judged[~judged[KEY].apply(tuple, axis=1).isin(set(used.apply(tuple, axis=1)))]
        n = min(25, judged["same_fact"].value_counts().min())  # the same number of each judge answer
        rng = np.random.default_rng(618)
        picked = pd.concat([part.iloc[rng.permutation(len(part))[:n]] for _, part in judged.groupby("same_fact")])
        picked = picked.iloc[rng.permutation(len(picked))]
        notes = C.gold().set_index("sheet_row")["note_text"]
        sheet = picked[KEY].assign(note_text=picked["sheet_row"].map(notes),
                                   passage=[C.passage(n, s, e) for n, s, e in zip(picked["narrator"], picked["start"], picked["end"])],
                                   same_fact="")
        sheet.to_csv(path, index=False)
        print(f"wrote {len(sheet)} pairs to {path}")
    else:
        check = pd.read_csv(check_file(args.round), dtype={"same_fact": str}, keep_default_na=False)
        check = check[check["same_fact"].str.strip().str.lower().isin(["y", "n", "yes", "no"])]
        merged = check.merge(pd.read_csv(JUDGED), on=KEY, suffixes=("_person", "_judge"))
        person = merged["same_fact_person"].str.strip().str.lower().str.startswith("y")
        agree = float((person == merged["same_fact_judge"].astype(bool)).mean())
        print(f"judge agrees with the person on {agree:.1%} of {len(merged)} labeled pairs (needs >= 90%)")


if __name__ == "__main__":
    main()

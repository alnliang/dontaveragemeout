"""Semantic matching for evaluate_collection.py: a fixed judge decides whether picks state the same fact as notes.

run: for every picks file and sample, each note no capped pick (3x) matches strictly gets its K most similar capped
picks (sentence embeddings) as candidates; new pairs go to the judge, all decisions go to outputs/collection/judged.csv,
and each run's candidates to judge_candidates.csv (a run's semantic matches count only its own candidates).
sample --round N: writes 50 blind pairs from the current runs' candidates, not used in earlier rounds, 25 of each
judge answer (fewer of each if either answer has fewer than 25 unused pairs), to data/expansion/judge_check.csv
(round 1) or judge_check_N.csv, for a person to label (same_fact: y or n).
agree --round N [--labeler NAME]: the judge's agreement with that round's labels (or a second person's copy of them,
judge_check_N_NAME.csv); section 5 requires at least 90%.
people --round N --labeler NAME: how often two people agree on the same round: the round's labels against NAME's.
people --part N --labeler NAME: the same for fallback part N against NAME's blind overlap copy
       (review_sheets.py build fallback --part N --labeler NAME).
fallback --runs R ... [--part N] [--decoys 50] [--split test]: the person check that replaces the judge when it misses
90% (section 8); test narrators unless --split dev. For part 2 and later, list every run checked so far plus the new
ones, so the decoys come from all of them and the sheet doesn't reveal which pipeline triggered the part.
Writes data/expansion/fallback_check_N.csv: every pair the judge accepted among the runs' own candidates (first sample),
plus --decoys random pairs it rejected, minus pairs earlier parts already hold, shuffled. The judge's answers and the
run names are left out so labelers see neither. evaluate_collection.py then uses the labels in place of the judge's.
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
def check_file(round_, labeler=""):
    name = ("judge_check" if round_ == 1 else f"judge_check_{round_}") + (f"_{labeler}" if labeler else "")
    return ROOT / "data" / "expansion" / f"{name}.csv"
def fallback_file(part, labeler=""):
    return ROOT / "data" / "expansion" / (f"fallback_check_{part}" + (f"_{labeler}" if labeler else "") + ".csv")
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


def fallback_pairs(judged, cands, runs, narrators, decoys, exclude, seed):
    """(pairs, accepted, rejected): the judge's accepted pairs among `runs`' own first-sample candidates for
    `narrators`, plus up to `decoys` random rejected ones, without the pairs in `exclude`, in shuffled order."""
    c = cands[cands["run"].isin(runs) & (cands["sample"] == 0) & cands["narrator"].isin(narrators)][KEY]
    c = c.drop_duplicates().merge(judged[KEY + ["same_fact"]], on=KEY)
    c = c[[t not in exclude for t in c[KEY].itertuples(index=False, name=None)]]
    yes, no = c[c["same_fact"].astype(bool)], c[~c["same_fact"].astype(bool)]
    rng = np.random.default_rng(seed)
    picked = pd.concat([yes, no.iloc[rng.permutation(len(no))[:decoys]]])
    return picked.iloc[rng.permutation(len(picked))][KEY].reset_index(drop=True), len(yes), min(decoys, len(no))


def labels(path):
    """{pair: same fact?} for a check file's rows answered y or n."""
    df = pd.read_csv(path, dtype={"same_fact": str}, keep_default_na=False)
    df = df[df["same_fact"].str.strip().str.lower().isin(["y", "n", "yes", "no"])]
    return {(n, int(s), int(e), int(r)): f.strip().lower().startswith("y")
            for n, s, e, r, f in zip(df["narrator"], df["start"], df["end"], df["sheet_row"], df["same_fact"])}


def kappa(a, b):
    """(share of agreement, Cohen's kappa) for two equal-length lists of yes/no answers."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return po, (po - pe) / (1 - pe) if pe < 1 else 1.0


def decisions(reqs, alias):
    by_id = {r["id"]: r for r in llm.load_responses(alias)}
    rows = [dict({k: r[k] for k in KEY}, same_fact=by_id[r["id"]]["parsed"]["same_fact"])
            for r in reqs if (by_id.get(r["id"]) or {}).get("parsed")]
    return pd.DataFrame(rows, columns=KEY + ["same_fact"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["run", "sample", "agree", "fallback", "people"])
    ap.add_argument("--split", choices=["dev", "test"], help="dev by default; test for fallback")
    ap.add_argument("--k", type=int, default=3, help="candidate picks per unmatched note")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--round", type=int, default=1, help="which labeled check to write or score")
    ap.add_argument("--runs", nargs="+", help="fallback: the runs to check, e.g. P5 P0_opus (picks file names)")
    ap.add_argument("--part", type=int, help="fallback: which part to write, 1 by default (later parts add runs); "
                    "people: score fallback part N instead of a judge-check round")
    ap.add_argument("--decoys", type=int, default=50, help="fallback: rejected pairs mixed in")
    ap.add_argument("--labeler", default="", help="agree/people: a second person's copy (judge_check_N_NAME.csv)")
    args = ap.parse_args()
    if args.action != "fallback":
        args.split = args.split or "dev"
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
    elif args.action == "fallback":
        args.part = args.part or 1
        split = args.split or "test"  # the fallback is for the test narrators; dev only when asked for
        path = fallback_file(args.part)
        if path.exists():
            raise SystemExit(f"{path} exists; it holds a person's labels")
        if not args.runs:
            raise SystemExit("name the runs to check with --runs: every run checked so far plus any now within 5 points")
        for f in (JUDGED, CANDIDATES, *(fallback_file(p) for p in range(1, args.part))):
            if not f.exists():
                raise SystemExit(f"{f} is missing; run judge_collection.py run --split {split} or build earlier parts first")
        gold = C.gold()
        gold = gold[gold["narrator"].isin(C.DEV) == (split == "dev")]
        cands, judged = pd.read_csv(CANDIDATES), pd.read_csv(JUDGED)
        mine = cands[cands["run"].isin(args.runs) & (cands["sample"] == 0) & cands["narrator"].isin(gold["narrator"])]
        missing = sorted(set(args.runs) - set(mine["run"]))
        if missing:
            raise SystemExit(f"no {split} candidates for {missing}; run judge_collection.py run --split {split}")
        decided = set(judged[KEY].itertuples(index=False, name=None))
        undecided = {t for t in mine[KEY].itertuples(index=False, name=None) if t not in decided}
        if undecided:
            raise SystemExit(f"{len(undecided)} candidate pairs have no judge decision yet; rerun "
                             f"judge_collection.py run --split {split} until every pair is judged")
        notes = gold.set_index("sheet_row")
        # judge_candidates.csv keeps no note text, so each pair's answer in judged.csv must be the judge's cached answer
        # for the note's current wording (latest response per request, as decisions() reads them).
        model = dict(cfg["models"][alias], alias=alias)
        latest = {r["id"]: r for r in llm.load_responses(alias)}
        cached = {i: r["parsed"]["same_fact"] for i, r in latest.items() if r.get("parsed")}
        verdict = dict(zip(judged[KEY].itertuples(index=False, name=None), judged["same_fact"].astype(bool)))
        stale = {t for t in set(mine[KEY].itertuples(index=False, name=None))
                 if t[3] not in notes.index or notes.loc[t[3], "narrator"] != t[0]
                 or cached.get(C.judge_request(*t, notes.loc[t[3], "note_text"], model)["id"]) != verdict[t]}
        if stale:
            raise SystemExit(f"{len(stale)} candidate pairs no longer match the judge's answers (a note gone or "
                             f"reworded, or the judge's prompt, settings or passages changed since it answered); "
                             f"rebuild picks and rerun judge_collection.py run --split {split}")
        exclude = {t for p in range(1, args.part) for t in pd.read_csv(fallback_file(p))[KEY].itertuples(index=False, name=None)}
        pairs, accepted, rejected = fallback_pairs(judged, cands, args.runs, set(gold["narrator"]),
                                                   args.decoys, exclude, seed=618 + args.part)
        sheet = pairs.assign(note_text=pairs["sheet_row"].map(notes["note_text"]),
                             passage=[C.passage(n, s, e) for n, s, e in zip(pairs["narrator"], pairs["start"], pairs["end"])],
                             same_fact="")
        sheet.to_csv(path, index=False)
        print(f"wrote {len(sheet)} {split} pairs ({gold['narrator'].nunique()} narrators) to {path}: {accepted} the judge "
              f"accepted and {rejected} it rejected, shuffled (about {round(len(sheet) * 36 / 60)} minutes to label)")
    elif args.action == "people":
        if not args.labeler:
            raise SystemExit("name the second person's copy with --labeler")
        files = (fallback_file(args.part), fallback_file(args.part, args.labeler)) if args.part else \
            (check_file(args.round), check_file(args.round, args.labeler))
        first, second = labels(files[0]), labels(files[1])
        both = sorted(set(first) & set(second))
        po, k = kappa([first[t] for t in both], [second[t] for t in both])
        print(f"{f'part {args.part}' if args.part else f'round {args.round}'}: the two people agree on {po:.1%} of {len(both)} pairs both labeled (Cohen's kappa {k:.2f}); "
              f"{sum(first[t] and not second[t] for t in both)} yes/no and {sum(second[t] and not first[t] for t in both)} no/yes")
    else:
        check = pd.read_csv(check_file(args.round, args.labeler), dtype={"same_fact": str}, keep_default_na=False)
        check = check[check["same_fact"].str.strip().str.lower().isin(["y", "n", "yes", "no"])]
        merged = check.merge(pd.read_csv(JUDGED), on=KEY, suffixes=("_person", "_judge"))
        person = merged["same_fact_person"].str.strip().str.lower().str.startswith("y")
        agree = float((person == merged["same_fact_judge"].astype(bool)).mean())
        print(f"judge agrees with the person on {agree:.1%} of {len(merged)} labeled pairs (needs >= 90%)")


if __name__ == "__main__":
    main()

"""Lets a fixed LLM judge decide whether a pick states the same fact as a hand-picked note, for the notes data expansion.
This gives the semantic matching that evaluate_collection.py uses next to strict span overlap, and it builds the sheets people label to check the judge.
Input: pick files in outputs/collection/picks, the hand-picked notes, and configs/expansion.yaml. Output: outputs/collection/judged.csv, outputs/collection/judge_candidates.csv, and label sheets in data/expansion (judge_check*.csv, fallback_check_N.csv).
Actions:
    run: finds candidate pairs (each note not strictly matched by a capped pick gets its most similar picks by sentence embeddings), sends new pairs to the judge and saves all decisions.
    sample: writes 50 blind pairs (25 of each judge answer when possible) for a person to label.
    agree: the judge's agreement with a person's labels; the design requires at least 90 percent.
    people: how often two people agree on the same round or fallback part.
    fallback: writes the person check that replaces the judge when it misses 90 percent (test narrators unless --split dev).
Names:
    EMBED: the sentence-embedding model name and its pinned revision.
    PICKS: folder with the picks files.
    JUDGED: file holding every judge decision.
    CANDIDATES: file holding each run's candidate pairs.
    KEY: the columns that identify a pair of pick and note."""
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
    """Takes:
        round_: the label round number (1 uses the plain file name).
        labeler: a second person's name, or empty for the main copy.
    Returns:
        The path of the judge-check CSV for that round and labeler.
    Purpose:
        Names the file where a round's blind pairs and labels are kept.
    Variables:
        name: the file name without folder and extension."""
    name = ("judge_check" if round_ == 1 else f"judge_check_{round_}") + (f"_{labeler}" if labeler else "")
    return ROOT / "data" / "expansion" / f"{name}.csv"
def fallback_file(part, labeler=""):
    """Takes:
        part: the fallback part number.
        labeler: a second person's name, or empty for the main copy.
    Returns:
        The path of the fallback-check CSV for that part and labeler.
    Purpose:
        Names the file where a fallback part's blind pairs and labels are kept."""
    return ROOT / "data" / "expansion" / (f"fallback_check_{part}" + (f"_{labeler}" if labeler else "") + ".csv")
KEY = ["narrator", "start", "end", "sheet_row"]


def candidates(gold, k):
    """Takes:
        gold: the hand-picked notes table.
        k: how many most similar picks each note gets.
    Returns:
        A DataFrame of candidate pairs: run, sample, narrator, start, end, sheet_row, note_text.
    Purpose:
        For every picks file and sample, takes each note that no capped pick matches strictly and pairs it with its k most similar capped picks by sentence-embedding similarity.
    Variables:
        embed: the sentence-embedding model.
        pairs: the output rows.
        path: one picks file.
        p: a path in the file search, then one pick row.
        picks: the picks of one file, limited to the gold narrators.
        sample: the sample index.
        part: the picks of one sample.
        top: the capped picks of that sample.
        strict: sheet_rows already matched strictly.
        narrator: the narrator name.
        notes: that narrator's unmatched notes.
        mine: that narrator's capped picks.
        sims: similarity of each note to each pick.
        note: one note row.
        row: the similarities of one note.
        j: index of a similar pick.
        _: an unused part of a tuple."""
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
    """Takes:
        judged: the table of judge decisions.
        cands: the candidate pairs table.
        runs: the runs to check.
        narrators: the narrators to include.
        decoys: the most rejected pairs to mix in.
        exclude: pairs (as tuples) already held by earlier parts.
        seed: the random seed.
    Returns:
        A tuple (pairs, accepted, rejected): the shuffled pairs, the number the judge accepted, and the number of rejected decoys used.
    Purpose:
        Picks the judge's accepted pairs among the runs' own first-sample candidates, plus up to decoys random rejected ones, without the pairs in exclude.
    Variables:
        c: the candidate pairs, then those with judge answers.
        t: one pair as a tuple.
        yes: pairs the judge accepted.
        no: pairs the judge rejected.
        rng: the random generator.
        picked: accepted pairs plus decoys."""
    c = cands[cands["run"].isin(runs) & (cands["sample"] == 0) & cands["narrator"].isin(narrators)][KEY]
    c = c.drop_duplicates().merge(judged[KEY + ["same_fact"]], on=KEY)
    c = c[[t not in exclude for t in c[KEY].itertuples(index=False, name=None)]]
    yes, no = c[c["same_fact"].astype(bool)], c[~c["same_fact"].astype(bool)]
    rng = np.random.default_rng(seed)
    picked = pd.concat([yes, no.iloc[rng.permutation(len(no))[:decoys]]])
    return picked.iloc[rng.permutation(len(picked))][KEY].reset_index(drop=True), len(yes), min(decoys, len(no))


def labels(path):
    """Takes:
        path: a check CSV file.
    Returns:
        A dict {(narrator, start, end, sheet_row): True if same fact} for the rows answered y or n.
    Purpose:
        Reads a person's labels from a check sheet.
    Variables:
        df: the sheet, keeping only answered rows.
        n: narrator.
        s: start.
        e: end.
        r: sheet_row.
        f: the person's answer text."""
    df = pd.read_csv(path, dtype={"same_fact": str}, keep_default_na=False)
    df = df[df["same_fact"].str.strip().str.lower().isin(["y", "n", "yes", "no"])]
    return {(n, int(s), int(e), int(r)): f.strip().lower().startswith("y")
            for n, s, e, r, f in zip(df["narrator"], df["start"], df["end"], df["sheet_row"], df["same_fact"])}


def kappa(a, b):
    """Takes:
        a: first list of yes/no answers.
        b: second list of yes/no answers, same length.
    Returns:
        A tuple (share of agreement, Cohen's kappa).
    Purpose:
        Measures how much two label lists agree; kappa corrects for agreement by chance.
    Variables:
        po: observed agreement.
        pe: agreement expected by chance."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return po, (po - pe) / (1 - pe) if pe < 1 else 1.0


def decisions(reqs, alias):
    """Takes:
        reqs: the judge request dicts.
        alias: the judge model's key in the config.
    Returns:
        A DataFrame of the pair key columns plus same_fact for requests that have a parsed answer.
    Purpose:
        Reads the judge's cached responses back into a table.
    Variables:
        by_id: responses keyed by request id.
        r: one response or request.
        k: a key column name.
        rows: the output rows."""
    by_id = {r["id"]: r for r in llm.load_responses(alias)}
    rows = [dict({k: r[k] for k in KEY}, same_fact=by_id[r["id"]]["parsed"]["same_fact"])
            for r in reqs if (by_id.get(r["id"]) or {}).get("parsed")]
    return pd.DataFrame(rows, columns=KEY + ["same_fact"])


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing.
    Purpose:
        Reads the command line and runs one action: run, sample, agree, fallback or people.
    Errors:
        Stops with SystemExit when a label file that holds a person's labels already exists, when --runs or --labeler is missing, when needed files or candidates are missing, when candidate pairs have no judge decision, or when a judge answer no longer matches its note or prompt.
    Variables:
        ap: the argument parser.
        r: a round number, a response or a request.
        p: a part number or a candidate row.
        n: the number of pairs per answer, or a narrator.
        s: span start.
        e: span end.
        f: a required file, or a person's yes/no answer.
        t: a pair as a tuple.
        i: a request id.
        k: Cohen's kappa.
        po: share of agreement.
        _: an unused part of a tuple."""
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

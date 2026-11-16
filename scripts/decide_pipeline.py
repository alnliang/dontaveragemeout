"""Applies the pre-registered pipeline decision rules (section 6) to the test-split scores of the notes data expansion.
This is the notes data expansion (silver notes from transcripts), the step that compares candidate pipelines after test scoring (docs/data_expansion.md, section 8, "After test scoring (2026-11-12)").
It reads outputs/collection_eval/test/ (written by evaluate_collection.py --split test), the picks, the judge's decisions and the response caches.
It writes decision.md and decision.json into outputs/collection_eval/test/ and changes no scores.
The checks are rule 6.1 (picks outside the narrator's own turns), rule 6.2 (cluster agreement measured by kappa, a 0-to-1 agreement score corrected for chance, with the judge's matches and with strict matches only), rule 6.3 (ties between runs and Opus cost per narrator), and how wrong the judge would have to be to change the top run's lead.

Names:
    OUT: folder with the test-split scores and where the decision files are written.
    IDENTITY: the two clusters that hold identity statements (Pronouns and Identity Self-Description).
    CARC: for each run, which parts must run on CARC, the university computing cluster (Gemma, the selector, or both).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from averagemeout import collection as C
from averagemeout import collection_eval as E
from averagemeout import llm
from averagemeout import retrieval as R
from averagemeout.data import OUTPUTS, load_config

sys.path.insert(0, str(Path(__file__).parent))
import evaluate_collection as EV  # noqa: E402

OUT = OUTPUTS / "collection_eval" / "test"
IDENTITY = ("Pronouns", "Identity Self-Description")
CARC = {"P1_gemma4": "Gemma", "P2": "Gemma", "P4-selector_opus": "selector", "P5": "Gemma and selector"}


def interval(text):
    """Takes:
        text: a summary cell holding a mean followed by a confidence interval.
    Returns:
        A tuple of three floats: mean, low end and high end (the first three numbers found in text).
    Purpose:
        Reads the numbers out of a score cell that was written as text.
    Variables:
        x: one number found in the text, as a string.
    """
    return tuple(float(x) for x in re.findall(r"[\d.]+", text)[:3])


def ties(summary, kappa_min=0.6):
    """Takes:
        summary: table with one row per run and the columns run, cluster_kappa and semantic_recall_cap3.
        kappa_min: lowest cluster kappa a run may have to be considered.
    Returns:
        A tuple: the top run's name, the sorted tie set by the rule's text, and the sorted tie set by the 5-point gap alone.
    Purpose:
        Finds the best run and the runs that cannot be told apart from it. Intervals overlap when neither lies wholly above the other.
    Variables:
        s: the rows of summary that pass the kappa limit.
        iv: for each run, its (mean, low, high) semantic recall.
        r: a run name.
        v: a score cell as text.
        top: the run with the highest mean.
        close: runs under 5 points below the top run.
        overlap: runs whose interval overlaps the top run's interval.
    """
    s = summary[summary["cluster_kappa"] >= kappa_min]
    iv = {r: interval(v) for r, v in zip(s["run"], s["semantic_recall_cap3"])}
    top = max(iv, key=lambda r: iv[r][0])
    close = {r for r in iv if round(iv[top][0] - iv[r][0], 6) < 0.05}  # rounded: 0.850 - 0.800 is 0.04999... in floats
    overlap = {r for r in iv if iv[r][2] >= iv[top][1] and iv[r][1] <= iv[top][2]}
    return top, sorted(close | overlap), sorted(close)


def first_sample(picks):
    """Takes:
        picks: table of a run's picks with a sample column.
    Returns:
        The rows of picks that belong to the first (lowest numbered) sample.
    Purpose:
        Keeps one sample per run, as the scored value does.
    """
    return picks[picks["sample"] == picks["sample"].min()]


def off_narrator(picks, gold):
    """Takes:
        picks: table of a run's picks.
        gold: table of the hand-picked notes of the test narrators.
    Returns:
        A dict of four counts: scored picks, picks outside the narrator's own turns, identity picks, and identity picks outside the narrator's turns.
    Purpose:
        Checks rule 6.1: which scored picks (first sample, 3x cap) are not the narrator's own words.
    Variables:
        top: the scored picks after the cap.
        off: for each scored pick, true when it lies outside the narrator's turns.
        ident: for each scored pick, true when it is in an identity cluster.
        n: the pick's narrator.
        s: the pick's start position in the transcript.
        e: the pick's end position in the transcript.
    """
    top = E.capped(first_sample(picks), gold, 3)
    off = np.array([not C.in_narrator_turn(n, s, e) for n, s, e in zip(top["narrator"], top["start"], top["end"])],
                   dtype=bool)
    ident = top["cluster"].isin(IDENTITY).to_numpy()
    return dict(scored_picks=len(top), off_narrator=int(off.sum()), identity_picks=int(ident.sum()),
                identity_off_narrator=int((off & ident).sum()))


def cluster_pairs(picks, gold, judged):
    """Takes:
        picks: table of a run's picks.
        gold: table of the hand-picked notes.
        judged: the judge's accepted pairs for this run and sample.
    Returns:
        A table with the columns narrator, true (the team's cluster) and pred (the run's cluster), one row per note the run found.
    Purpose:
        Pairs each found note with its team cluster and the run's cluster, as evaluate_collection.clusters does.
    Variables:
        top: the scored picks after the cap.
        best: for each gold note row, the index of its highest scoring matching pick.
        i: index of a pick in top.
        row: sheet row of a gold note.
        g: the gold table indexed by sheet row.
        r: a sheet row of a gold note.
    """
    top = E.capped(first_sample(picks), gold, 3)
    best = {}
    for i, row in E.matches(top, gold, judged)["semantic"]:
        if row not in best or top.at[i, "score"] > top.at[best[row], "score"]:
            best[row] = i
    g = gold.set_index("sheet_row")
    return pd.DataFrame([(g.at[r, "narrator"], g.at[r, "cluster"], top.at[i, "cluster"]) for r, i in best.items()],
                        columns=["narrator", "true", "pred"])


def kappa(pairs):
    """Takes:
        pairs: table with the columns true and pred, as cluster_pairs returns.
    Returns:
        Cohen's kappa (agreement between the team's clusters and the run's clusters, beyond chance) as a float.
    Purpose:
        Scores cluster agreement over the 20 clusters, as collection_eval.cluster_agreement does.
    """
    return E.cohen_kappa_score(pairs["true"], pairs["pred"], labels=list(C.CLUSTERS))


def kappa_under(pairs, cut=0.6, n=2000, seed=618):
    """Takes:
        pairs: table with the columns narrator, true and pred.
        cut: kappa value to compare with.
        n: number of resamples.
        seed: seed of the random generator, so the result repeats.
    Returns:
        A float: the share of resamples whose cluster kappa is under cut.
    Purpose:
        Measures how often a different draw of narrators would push kappa below the limit. Whole narrators are resampled with replacement.
    Variables:
        rng: the random generator.
        groups: the pairs of each narrator, one table per narrator.
        draws: the kappa of each resample.
        j: index of a narrator group chosen for a resample.
        p: the pairs of one narrator.
        _: unused loop counter.
    """
    rng, groups = np.random.default_rng(seed), [p for _, p in pairs.groupby("narrator")]
    draws = [kappa(pd.concat([groups[j] for j in rng.integers(len(groups), size=len(groups))])) for _ in range(n)]
    return float(np.mean(np.array(draws) < cut))


def spend(cfg, names):
    """Takes:
        cfg: the loaded configs/expansion.yaml settings.
        names: list of the test narrators.
    Returns:
        A dict from run name to Opus dollars per test narrator, measured from the cached responses.
    Purpose:
        Works out what each run costs. Gemma and the selector run on CARC, so they cost nothing here.
    Variables:
        prices: Opus price per million tokens.
        opus: the Opus model settings with an alias added.
        cached: cached Opus responses by request id.
        p1: the P1 Opus requests for all samples.
        one: cost per narrator of the first sample only.
        three: cost per narrator of all three samples.
        p3: cost per narrator of the P3 requests.
        n: a narrator name.
        r: a request.
    """
    prices, opus = cfg["models"]["opus"]["usd_per_mtok"], dict(cfg["models"]["opus"], alias="opus")
    cached = {r["id"]: r for r in llm.load_responses("opus")}

    def usd(reqs):
        """Takes:
            reqs: list of API requests.
        Returns:
            A float: the Opus dollars per narrator for those requests that are in the cache.
        Purpose:
            Prices a set of requests, counting each request id once.
        Variables:
            r: a request.
        """
        return llm.cost([cached[r["id"]] for r in {r["id"]: r for r in reqs}.values() if r["id"] in cached],
                        prices) / len(names)

    p1 = C.pipeline_requests(cfg, "P1", "opus", names, 3)
    one, three = usd([r for r in p1 if r["sample"] == 0]), usd(p1)
    p3 = usd([R.p3_request(n, opus, 0) for n in names])
    return {"P0_opus": usd(C.pipeline_requests(cfg, "P0", "opus", names, 1)), "P1_opus": three,
            "P1_opus, one sample": one, "P2": three, "P3_opus": p3, "P4-selector_opus": one, "P5": three + p3,
            "P1_gemma4": 0.0}


def sensitivity(per_narrator, top):
    """Takes:
        per_narrator: table of recall per narrator, run, cap and sample.
        top: name of the top run.
    Returns:
        A table with one row per other run and one column per share p, holding the top run's lead in mean recall.
    Purpose:
        Shows how the top run's lead changes if only a share p of the judge-only matches is real, with the same p for every run.
    Variables:
        first: per narrator rows with cap 3 and each run's first sample.
        strict: strict recall, narrator by run.
        semantic: semantic recall (strict plus judge-only matches), narrator by run.
        rows: the lead of the top run for each p.
        p: the share of judge-only matches counted as real.
        corrected: recall with only that share of judge-only matches counted.
    """
    first = per_narrator[(per_narrator["cap"] == 3) &
                         (per_narrator["sample"] == per_narrator.groupby("run")["sample"].transform("min"))]
    strict = first.pivot(index="narrator", columns="run", values="strict_recall")
    semantic = first.pivot(index="narrator", columns="run", values="semantic_recall")
    rows = {}
    for p in (1.0, 0.8, 0.64, 0.45, 0.3, 0.0):
        corrected = strict + p * (semantic - strict)
        rows[f"p={p:g}"] = (corrected[top].mean() - corrected.mean()).drop(top).round(3)
    return pd.DataFrame(rows)


def post_hoc_p6(cfg, runs, gold, judged):
    """Takes:
        cfg: the loaded configs/expansion.yaml settings.
        runs: dict from run name to that run's picks on the test narrators.
        gold: table of the hand-picked notes of the test narrators.
        judged: the judge's accepted pairs, by (run, sample).
    Returns:
        A dict of recall, kappa, trans woman recall, pick count and the number of picks found by both runs.
    Purpose:
        Scores the P6 pipeline (configs/expansion.yaml p6) after the fact, merged from the first samples of the scored runs.
    Variables:
        p6: the p6 settings (which runs to merge and where spans and clusters come from).
        merged: the gated merged picks.
        acc: the judge's accepted pairs of the merged runs.
        g: gold notes of the narrators in merged.
        s: recall scores per narrator.
        r: a run name.
        group: identity group of each narrator.
        by_group: mean semantic recall by identity group.
    """
    p6 = cfg["p6"]
    merged = C.gate(C.merge({r: first_sample(runs[r]) for r in p6["runs"]}, span_from=p6["span_from"],
                            cluster_from=p6["cluster_from"]))[0]  # gated, as the expansion's P6 is
    acc = frozenset().union(*(judged.get((r, 0), frozenset()) for r in p6["runs"]))
    g = gold[gold["narrator"].isin(merged["narrator"])]
    s = E.scores(merged, g, 3, acc)
    group = pd.read_csv(C.TDIR / "manifest.csv").set_index("narrator")["group"]
    by_group = s.groupby(s["narrator"].map(group))["semantic_recall"].mean()
    return dict(semantic_recall=round(float(s["semantic_recall"].mean()), 3),
                strict_recall=round(float(s["strict_recall"].mean()), 3),
                kappa=round(float(kappa(cluster_pairs(merged, g, acc))), 3),
                trans_woman_recall=round(float(by_group.get("trans_woman", np.nan)), 3),
                picks=len(merged), found_by_both=int((merged["found_by"] == ",".join(sorted(p6["runs"]))).sum()))


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing.
    Purpose:
        Runs all the section 6 checks on the test scores, then writes and prints decision.json and decision.md.
    Variables:
        cfg: the loaded configs/expansion.yaml settings.
        gold: hand-picked notes of the test narrators.
        names: sorted test narrator names.
        summary: table of scores per run.
        per_narrator: table of scores per narrator and run.
        judged: the judge's accepted pairs, by (run, sample).
        runs: dict from run name to its picks on the test narrators.
        r: a run name.
        p: the picks of a run.
        report: the results that go to decision.json.
        run: name of the run being checked.
        picks: that run's picks.
        g: gold notes of the narrators in picks.
        first: the first sample's picks.
        acc: the judge's accepted pairs for that run.
        inside: first-sample picks inside the narrator's turns.
        n: the pick's narrator.
        s: the pick's start position.
        e: the pick's end position.
        gated: scores with off-narrator picks dropped before the cap.
        pairs: cluster pairs using the judge's matches.
        strict_pairs: cluster pairs using strict matches only.
        row: the run's row in summary.
        top: name of the top run.
        literal: tie set by the rule's text.
        gap_only: tie set by the 5-point gap alone.
        cost: Opus dollars per narrator for each run.
        usd: the dollar cost of one run.
        chosen: the cheapest run of the tie set.
        sens: table of the top run's lead for each share p.
        worst: the top run's lead if only shared accepted pairs count.
        g_top: gold notes for the top run.
        first_top: the top run's first sample picks.
        acc_top: the top run's accepted pairs.
        shared: the top run's recall counting only pairs both runs have.
        groups: semantic recall by identity group and run.
        table: the runs table written to the report.
        lines: the lines of decision.md.
        v: a lead value in worst.
        _: a value that is not used.
    """
    cfg = load_config("configs/expansion.yaml")
    gold = C.gold()
    gold = gold[~gold["narrator"].isin(C.DEV)]
    names = sorted(gold["narrator"].unique())
    summary = pd.read_csv(OUT / "summary.csv")
    per_narrator = pd.read_csv(OUT / "per_narrator.csv")
    judged = EV.judged(narrators=set(names))
    runs = {r: pd.read_csv(EV.PICKS / f"{r}.csv") for r in summary["run"]}
    runs = {r: p[p["narrator"].isin(names)] for r, p in runs.items()}

    def scored(run, picks):
        """Takes:
            run: name of the run.
            picks: that run's picks.
        Returns:
            A tuple: gold notes of the narrators in picks, the first sample's picks, and the judge's accepted pairs for that sample.
        Purpose:
            Collects what is needed to score one run's first sample.
        Variables:
            g: gold notes of the narrators in picks.
            first: the first sample's picks.
            acc: the judge's accepted pairs for that run and sample.
        """
        g = gold[gold["narrator"].isin(picks["narrator"])]
        first = first_sample(picks)
        acc = judged.get((run, int(first["sample"].min())), frozenset())
        return g, first, acc

    report = dict(runs={})
    for run, picks in runs.items():
        g, first, acc = scored(run, picks)
        inside = first[[C.in_narrator_turn(n, s, e) for n, s, e in zip(first["narrator"], first["start"], first["end"])]]
        gated = E.scores(inside, g, 3, acc)
        pairs, strict_pairs = cluster_pairs(picks, g, acc), cluster_pairs(picks, g, frozenset())
        row = summary.set_index("run").loc[run]
        report["runs"][run] = dict(
            **off_narrator(picks, g),
            semantic_recall=row["semantic_recall_cap3"], strict_recall=interval(row["strict_recall_cap3"])[0],
            kappa=round(kappa(pairs), 3), kappa_strict_only=round(kappa(strict_pairs), 3),
            kappa_resamples_under_0_6=round(kappa_under(pairs), 3),
            stability=None if pd.isna(row.get("stability")) else float(row["stability"]),
            gated_semantic_lower_bound=round(float(gated["semantic_recall"].mean()), 3),
            gated_strict=round(float(gated["strict_recall"].mean()), 3),
            needs_carc=CARC.get(run, ""))
    top, literal, gap_only = ties(summary)
    cost = spend(cfg, names)
    for run, usd in cost.items():
        if run in report["runs"]:
            report["runs"][run]["opus_usd_per_narrator"] = round(usd, 3)
    report["p1_opus_one_sample_usd_per_narrator"] = round(cost["P1_opus, one sample"], 3)
    chosen = min(literal, key=lambda r: cost.get(r, np.inf))
    report.update(top=top, tie_set_rule_text=literal, tie_set_5_points_only=gap_only, chosen=chosen,
                  reading="cheapest run of the tie set by the rule's text (stability unmeasured for single-sample "
                          "runs, so cost alone decides; a reading made after seeing the scores)")
    sens = sensitivity(per_narrator, top)
    worst = {}
    g_top, first_top, acc_top = scored(top, runs[top])
    for run in literal:
        if run == top:
            continue
        _, _, acc = scored(run, runs[run])
        shared = E.scores(first_top, g_top, 3, acc_top & acc)["semantic_recall"].mean()
        worst[run] = round(float(shared - interval(report["runs"][run]["semantic_recall"])[0]), 3)
    report.update(sensitivity=sens.to_dict(orient="index"), worst_case_lead=worst)
    report["p6_post_hoc"] = post_hoc_p6(cfg, runs, gold, judged)
    groups = pd.read_csv(OUT / "by_group.csv").pivot(index="group", columns="run", values="semantic_recall")
    report["recall_by_group"] = groups.round(3).to_dict(orient="index")
    (OUT / "decision.json").write_text(json.dumps(report, indent=1, default=str))

    table = pd.DataFrame(report["runs"]).T
    lines = [
        "# Section 6 on the test scores (no person labels)", "",
        "Recorded in docs/data_expansion.md, section 8, \"After test scoring (2026-11-12)\". Every score is judge-only "
        "(an upper bound). No pipeline is selected under section 6: rule 6.1 fails as scored for every run, each "
        "having identity picks outside the narrator's own turns (all file Emmy Pritykin's \"They, them.\" as "
        "Alexandra Burrus's pronouns), and the blind check of rule 6.2 was not run.", "",
        f"- Top run: **{top}**. Tie set by rule 6.3's text (under 5 points, or overlapping intervals), among runs with "
        f"kappa >= 0.6: {', '.join(literal)}. By the 5-point gap alone: {', '.join(gap_only)}.",
        f"- Chosen by deviation: **{chosen}**, the {report['reading']}.",
        f"- P1_opus with one sample would cost ${cost['P1_opus, one sample']:.2f} per narrator.", "",
        "## Runs", "", table.to_markdown(), "",
        f"## Judge errors: {top}'s lead if only a share p of judge-only matches is real (same p for every run)", "",
        sens.to_markdown(), "",
        f"Worst case with unequal errors ({top} keeps only the accepted pairs the other run also has): "
        + ", ".join(f"{r} {v:+.3f}" for r, v in worst.items()) + ".", "",
        "## Semantic recall by identity group (first sample, 3x cap)", "", groups.round(3).to_markdown(), "",
        "## Post hoc: P6, P0_opus and P5 merged (the final expansion set)", "",
        "Designed after test scoring, so these figures are optimistic: three span and cluster choices were compared on "
        "these narrators before settling on P5's spans with P0's clusters. Semantic recall reuses the judge's answers "
        "on P0's and P5's own candidate pairs; P6's own candidates were not judged.", "",
        "| " + " | ".join(report["p6_post_hoc"]) + " |", "|" + "---|" * len(report["p6_post_hoc"]),
        "| " + " | ".join(str(v) for v in report["p6_post_hoc"].values()) + " |", ""]
    (OUT / "decision.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

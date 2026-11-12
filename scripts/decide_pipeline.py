"""Section 6 on the test scores, as recorded in docs/data_expansion.md, section 8, "After test scoring (2026-11-12)".

Reads outputs/collection_eval/test/ (written by evaluate_collection.py --split test), the picks, the judge's decisions
and the response caches; writes decision.md and decision.json next to them. No score changes.
- 6.1: each run's scored picks (first sample, 3x cap) outside the narrator's own turns, overall and in the Pronouns and
  Identity Self-Description clusters. Any such identity pick fails "no misgendering" as scored.
- 6.2: cluster kappa with the judge's matches (the scored value) and with strict matches only, and the share of
  narrator-bootstrap resamples under 0.6. The blind check was not run.
- 6.3: the tie set by the rule's text (under 5 points, or overlapping intervals) and by the 5-point gap alone, measured
  Opus spend per test narrator, and stability where it was measured.
- Judge errors: the top run's lead if a share p of judge-only matches is wrong for every run, and if every accepted
  pair only the top run found is wrong; and every run re-scored with off-narrator picks dropped before the cap (lower
  bounds: picks that move up into the cap were never judged).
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
    """(mean, low, high) from a summary cell such as "0.820 [0.768, 0.870]"."""
    return tuple(float(x) for x in re.findall(r"[\d.]+", text)[:3])


def ties(summary, kappa_min=0.6):
    """(top run, tie set by the rule's text, tie set by the 5-point gap alone) among runs whose scored cluster kappa
    is at least kappa_min. Intervals overlap when neither lies wholly above the other."""
    s = summary[summary["cluster_kappa"] >= kappa_min]
    iv = {r: interval(v) for r, v in zip(s["run"], s["semantic_recall_cap3"])}
    top = max(iv, key=lambda r: iv[r][0])
    close = {r for r in iv if round(iv[top][0] - iv[r][0], 6) < 0.05}  # rounded: 0.850 - 0.800 is 0.04999... in floats
    overlap = {r for r in iv if iv[r][2] >= iv[top][1] and iv[r][1] <= iv[top][2]}
    return top, sorted(close | overlap), sorted(close)


def first_sample(picks):
    return picks[picks["sample"] == picks["sample"].min()]


def off_narrator(picks, gold):
    """Scored picks (first sample, 3x cap) outside the narrator's own turns, overall and in the identity clusters."""
    top = E.capped(first_sample(picks), gold, 3)
    off = np.array([not C.in_narrator_turn(n, s, e) for n, s, e in zip(top["narrator"], top["start"], top["end"])],
                   dtype=bool)
    ident = top["cluster"].isin(IDENTITY).to_numpy()
    return dict(scored_picks=len(top), off_narrator=int(off.sum()), identity_picks=int(ident.sum()),
                identity_off_narrator=int((off & ident).sum()))


def cluster_pairs(picks, gold, judged):
    """(narrator, team cluster, run's cluster) for each note a run found, as evaluate_collection.clusters pairs them."""
    top = E.capped(first_sample(picks), gold, 3)
    best = {}
    for i, row in E.matches(top, gold, judged)["semantic"]:
        if row not in best or top.at[i, "score"] > top.at[best[row], "score"]:
            best[row] = i
    g = gold.set_index("sheet_row")
    return pd.DataFrame([(g.at[r, "narrator"], g.at[r, "cluster"], top.at[i, "cluster"]) for r, i in best.items()],
                        columns=["narrator", "true", "pred"])


def kappa(pairs):
    """Cohen's kappa over the 20 clusters, as collection_eval.cluster_agreement computes it."""
    return E.cohen_kappa_score(pairs["true"], pairs["pred"], labels=list(C.CLUSTERS))


def kappa_under(pairs, cut=0.6, n=2000, seed=618):
    """Share of narrator-bootstrap resamples whose cluster kappa is under `cut`."""
    rng, groups = np.random.default_rng(seed), [p for _, p in pairs.groupby("narrator")]
    draws = [kappa(pd.concat([groups[j] for j in rng.integers(len(groups), size=len(groups))])) for _ in range(n)]
    return float(np.mean(np.array(draws) < cut))


def spend(cfg, names):
    """Measured Opus dollars per test narrator for each run's API requests (Gemma and the selector run on CARC)."""
    prices, opus = cfg["models"]["opus"]["usd_per_mtok"], dict(cfg["models"]["opus"], alias="opus")
    cached = {r["id"]: r for r in llm.load_responses("opus")}

    def usd(reqs):
        return llm.cost([cached[r["id"]] for r in {r["id"]: r for r in reqs}.values() if r["id"] in cached],
                        prices) / len(names)

    p1 = C.pipeline_requests(cfg, "P1", "opus", names, 3)
    one, three = usd([r for r in p1 if r["sample"] == 0]), usd(p1)
    p3 = usd([R.p3_request(n, opus, 0) for n in names])
    return {"P0_opus": usd(C.pipeline_requests(cfg, "P0", "opus", names, 1)), "P1_opus": three,
            "P1_opus, one sample": one, "P2": three, "P3_opus": p3, "P4-selector_opus": one, "P5": three + p3,
            "P1_gemma4": 0.0}


def sensitivity(per_narrator, top):
    """The top run's lead over each run if a share p of judge-only matches is real, the same p for every run."""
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
    """P6 (configs/expansion.yaml p6) on the test narrators, merged from the scored runs' first samples."""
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

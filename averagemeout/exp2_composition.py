"""Build same-speaker detail combinations for every speaker in a split and measure how the details interact in probe scores.

This is shared code for Experiment 2 (detail combination: I / A / B / AB / BA inputs and interaction and order effects).
It takes a speaker's identity text (I) and two of their detail notes (A and B), and builds five exact texts: I, I+A, I+B, I+A+B and I+B+A.
It then reads a probe score (a probe is a small linear model that reads a number from the model's activations) for each text,
and computes interaction effects (does AB differ from adding A and B alone) and order effects (AB against BA).
Input is the pairs, notes and speaker split tables from averagemeout.data plus an optional review table; output is data frames of conditions, cases, exclusions, a review template, a manifest and the effect tables.
A candidate is structurally eligible, not automatically semantically incidental, so finished analyses should use a reviewed selection (--require-reviewed).
Names:
    CONDITIONS: the five condition labels, in order.
    CONDITION_COLUMNS, REVIEW_COLUMNS, CASE_COLUMNS, EXCLUSION_COLUMNS: the column order of the matching output tables.
    METRIC_PATTERN: regular expression for score columns that are affine (linear plus a constant) readouts of the activation.
"""
import hashlib
import itertools
import json
import re

import numpy as np
import pandas as pd

from averagemeout.data import select_experimental_pairs, text_id

CONDITIONS = ("I", "A", "B", "AB", "BA")
CONDITION_COLUMNS = ("group_id", "speaker_name", "split", "condition", "text_id", "text", "review_status")
REVIEW_COLUMNS = ("detail_id", "speaker_name", "baseline_id", "identity_text", "identity_text_type", "comparison_scope",
                 "sheet_rows", "source_note_rows", "detail_text", "detail_cluster", "detail_text_type",
                 "decision", "preserves_identity_meaning", "note")
CASE_COLUMNS = ("group_id", "speaker_name", "split", "baseline_id", "identity_text", "identity_text_type",
                "comparison_scope", "a_detail_id", "b_detail_id", "a_text", "b_text", "a_sheet_rows",
                "b_sheet_rows", "a_source_note_rows", "b_source_note_rows", "a_cluster", "b_cluster",
                "a_text_type", "b_text_type", "review_status")
EXCLUSION_COLUMNS = ("speaker_name", "baseline_id", "detail_id", "sheet_rows", "other_detail_id", "reason")
METRIC_PATTERN = re.compile(r"^(?:s|logit_[A-Za-z0-9_]+|repr_[A-Za-z0-9_]+_logit_[A-Za-z0-9_]+|axis_(?:manhood|womanhood|difference)_logit)$")


def stable_id(*parts):
    """Takes:
        *parts: values to hash together.
    Returns:
        A 24-character hex string that is the same for the same values.
    Purpose:
        Make a short stable id from several values, so separator characters inside text cannot make two different tuples collide.
    """
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()[:24]


def _normalized_tokens(value):
    """Takes:
        value: a text string.
    Returns:
        A list of lowercase word strings found in the text.
    Purpose:
        Split text into comparable words. Used only for comparison, the original text is never changed.
    """
    # Comparison only: original text is never transformed in an experimental input.
    return re.findall(r"\w+", value.casefold(), flags=re.UNICODE)


def details_overlap(a, b):
    """Takes:
        a: first detail text.
        b: second detail text.
    Returns:
        True if the two texts have the same words or one contains the other as a run of at least two words, else False.
    Purpose:
        Catch duplicate or nested details conservatively. It does not measure meaning similarity.
    Variables:
        aa: word list of a.
        bb: word list of b.
        small: the shorter word list.
        large: the longer word list.
        i: start position of a window in the longer list.
    """
    aa, bb = _normalized_tokens(a), _normalized_tokens(b)
    if aa == bb:
        return True
    small, large = sorted((aa, bb), key=len)
    return len(small) >= 2 and any(large[i:i + len(small)] == small for i in range(len(large) - len(small) + 1))


def _review_map(review):
    """Takes:
        review: a review table (or None) with columns detail_id, decision and preserves_identity_meaning.
    Returns:
        A dict from detail_id to (decision, preserves) text pairs. It is empty when review is None.
    Purpose:
        Read and check a human review table so later code can look up each detail's decision.
    Errors:
        ValueError when a required column is missing, a detail_id repeats, a decision is not pending, include or exclude,
        preserves is not true, false or blank, or include is set without preserves true. The run stops.
    Variables:
        required: the column names that must exist.
        result: the lookup being built.
        row: one review row as a dict.
        decision: the cleaned decision text, blank turned into "pending".
        preserves: the cleaned preserves_identity_meaning text.
    """
    if review is None:
        return {}
    required = {"detail_id", "decision", "preserves_identity_meaning"}
    if not required <= set(review):
        raise ValueError(f"review file needs columns {sorted(required)}")
    if review["detail_id"].duplicated().any():
        raise ValueError("review file contains duplicate detail_id")
    result = {}
    for row in review.to_dict("records"):
        decision = str(row["decision"]).strip().lower() or "pending"
        preserves = str(row["preserves_identity_meaning"]).strip().lower()
        if decision not in {"pending", "include", "exclude"}:
            raise ValueError(f"invalid review decision {decision!r}")
        if preserves not in {"", "true", "false"}:
            raise ValueError("preserves_identity_meaning must be true, false, or blank")
        if decision == "include" and preserves != "true":
            raise ValueError("include requires preserves_identity_meaning=true; otherwise leave pending/exclude")
        result[row["detail_id"]] = (decision, preserves)
    return result


def build_combinations(pairs, notes, splits, split="dev", review=None, require_reviewed=False,
                       max_cases_per_speaker=None, seed=618):
    """Takes:
        pairs: table of identity and detail pairs (reduced_text, removed_detail, full_text and type columns).
        notes: table of source notes (speaker_name, note_text), used to check a detail is one exact source note.
        splits: table that gives each speaker exactly one split.
        split: which split to build, dev, heldout or silver.
        review: optional review table with a decision for each detail.
        require_reviewed: if True, keep only details whose decision is include.
        max_cases_per_speaker: optional cap on cases kept per speaker, chosen by a seeded hash order.
        seed: number that fixes which cases survive the cap.
    Returns:
        A tuple of six: conditions (five rows per case), unique texts, cases, exclusions, review template, manifest dict.
        Identical texts share one text_id but keep their group and speaker.
    Purpose:
        Build candidate exact-text I / A / B / AB / BA inputs for Experiment 2 without changing any input table.
        Every dropped row is logged in exclusions with a reason.
    Errors:
        ValueError when the split is unknown, the cap is below 1, a speaker has several splits or none, the same baseline has
        conflicting metadata, or two texts share a text_id. The run stops.
    Variables:
        r: one row of pairs, or one detail row inside a sort key or lambda.
        x: one sheet row number.
        did: the stable id of one detail (speaker, baseline and detail text hashed together).
        a: the first detail of a pair, as a row dict.
        b: the second detail of the pair, as a row dict.
        k: a column name.
    """
    if split not in {"dev", "heldout", "silver"}:
        raise ValueError("split must be dev, heldout or silver")
    if max_cases_per_speaker is not None and max_cases_per_speaker < 1:
        raise ValueError("max_cases_per_speaker must be positive")
    if splits["speaker_name"].duplicated().any():
        raise ValueError("speaker must have exactly one split")
    if not set(pairs["speaker_name"]) <= set(splits["speaker_name"]):
        raise ValueError("every speaker needs an existing split")
    reviews = _review_map(review)
    known_detail_ids = {stable_id(r.speaker_name, r.reduced_text, r.removed_detail) for r in pairs.itertuples()}
    unknown_review_ids = sorted(set(reviews) - known_detail_ids)
    source = pairs.copy(deep=True)
    if "sheet_row" not in source:
        source["sheet_row"] = source.index + 2
    source = source[source["speaker_name"].isin(splits.loc[splits["split"] == split, "speaker_name"])]
    excluded, detail_rows = [], []
    experimental = select_experimental_pairs(source)
    for _, row in source.loc[~source.index.isin(experimental.index)].iterrows():
        excluded.append(dict(speaker_name=row.speaker_name, baseline_id=text_id(row.reduced_text),
                             detail_id="", sheet_rows=str(row.sheet_row), other_detail_id="", reason="not_experimental"))
    note_lookup = {}
    for index, row in notes.iterrows():
        note_lookup.setdefault((row.speaker_name, row.note_text), []).append(int(index) + 2)
    grouped = experimental.groupby(["speaker_name", "reduced_text", "removed_detail"], sort=False, dropna=False)
    for (speaker, baseline, detail), rows in grouped:
        did = stable_id(speaker, baseline, detail)
        common = dict(speaker_name=speaker, baseline_id=text_id(baseline), detail_id=did,
                      sheet_rows=";".join(str(x) for x in rows.sheet_row), other_detail_id="")
        reason = None
        if not baseline.strip() or not detail.strip():
            reason = "empty_baseline_or_detail"
        elif any(row.full_text != baseline + "\n\n" + detail for row in rows.itertuples()):
            reason = "assembly_mismatch"
        elif "\n\n" in detail:
            reason = "multi_note_block"
        elif (speaker, detail) not in note_lookup:
            reason = "not_exact_single_source_note"
        elif rows.identity_text_type.nunique() != 1 or rows.detail_text_type.nunique() != 1 or rows.comparison_scope.nunique() != 1:
            reason = "inconsistent_duplicate_metadata"
        decision, preserves = reviews.get(did, ("pending", ""))
        if reason is None and (decision == "exclude" or preserves == "false"):
            reason = "review_excluded"
        if reason is not None:
            excluded.append(common | {"reason": reason})
            continue
        clusters = "; ".join(dict.fromkeys(rows.detail_cluster))
        detail_rows.append(common | dict(identity_text=baseline, detail_text=detail,
            identity_text_type=rows.iloc[0].identity_text_type, detail_text_type=rows.iloc[0].detail_text_type,
            comparison_scope=rows.iloc[0].comparison_scope, detail_cluster=clusters,
            source_note_rows=";".join(map(str, note_lookup[(speaker, detail)])),
            decision=decision, preserves_identity_meaning=preserves, note=""))
    template = pd.DataFrame(detail_rows).reindex(columns=REVIEW_COLUMNS)
    # A review may contain the other split too; unknown IDs are surfaced by the CLI manifest.
    usable = []
    for row in detail_rows:
        if require_reviewed and row["decision"] != "include":
            excluded.append({k: row.get(k, "") for k in EXCLUSION_COLUMNS} | {"reason": "review_pending"})
        else:
            usable.append(row)
    by_baseline = {}
    for row in usable:
        by_baseline.setdefault((row["speaker_name"], row["identity_text"]), []).append(row)
    cases = []
    for (speaker, baseline), rows in by_baseline.items():
        for a, b in itertools.combinations(sorted(rows, key=lambda r: r["detail_id"]), 2):
            if details_overlap(a["detail_text"], b["detail_text"]):
                excluded.append(dict(speaker_name=speaker, baseline_id=text_id(baseline), detail_id=a["detail_id"],
                    sheet_rows=a["sheet_rows"], other_detail_id=b["detail_id"], reason="overlapping_details"))
                continue
            if a["identity_text_type"] != b["identity_text_type"] or a["comparison_scope"] != b["comparison_scope"]:
                raise ValueError("same exact baseline has conflicting identity metadata")
            row = dict(group_id=stable_id(speaker, baseline, a["detail_id"], b["detail_id"]), speaker_name=speaker,
                       split=split, baseline_id=text_id(baseline), identity_text=baseline,
                       identity_text_type=a["identity_text_type"], comparison_scope=a["comparison_scope"],
                       review_status="approved" if a["decision"] == b["decision"] == "include" else "unreviewed")
            for prefix, detail in (("a", a), ("b", b)):
                row.update({f"{prefix}_detail_id": detail["detail_id"], f"{prefix}_text": detail["detail_text"],
                            f"{prefix}_sheet_rows": detail["sheet_rows"], f"{prefix}_source_note_rows": detail["source_note_rows"],
                            f"{prefix}_cluster": detail["detail_cluster"], f"{prefix}_text_type": detail["detail_text_type"]})
            cases.append(row)
    n_all_cases = len(cases)
    if max_cases_per_speaker is not None:
        selected = []
        for speaker in sorted({row["speaker_name"] for row in cases}):
            group = sorted((r for r in cases if r["speaker_name"] == speaker),
                           key=lambda r: stable_id(str(seed), r["group_id"]))
            selected.extend(group[:max_cases_per_speaker])
        cases = selected
    cases.sort(key=lambda row: (row["speaker_name"], row["group_id"]))
    conditions = []
    for row in cases:
        identity, a, b = row["identity_text"], row["a_text"], row["b_text"]
        texts = {"I": identity, "A": identity + "\n\n" + a, "B": identity + "\n\n" + b,
                 "AB": identity + "\n\n" + a + "\n\n" + b, "BA": identity + "\n\n" + b + "\n\n" + a}
        for condition in CONDITIONS:
            conditions.append({k: row[k] for k in ("group_id", "speaker_name", "split", "review_status")} |
                              dict(condition=condition, text_id=text_id(texts[condition]), text=texts[condition]))
    conditions = pd.DataFrame(conditions, columns=CONDITION_COLUMNS)
    texts = conditions[["text_id", "text"]].drop_duplicates().reset_index(drop=True)
    if texts.text_id.duplicated().any():
        raise ValueError("text_id collision")
    cases = pd.DataFrame(cases, columns=CASE_COLUMNS)
    manifest = dict(schema_version=1, split=split, selection_mode="reviewed" if require_reviewed else "candidate",
                    seed=int(seed), max_cases_per_speaker=max_cases_per_speaker, n_source_pairs=len(source),
                    n_candidate_details=len(detail_rows), n_usable_details=len(usable),
                    n_groups_before_cap=n_all_cases, n_groups=len(cases), n_unique_texts=len(texts),
                    review_status_counts=cases.review_status.value_counts().to_dict(),
                    unknown_review_ids=unknown_review_ids,
                    limitations=["Candidate inclusion does not establish that a detail preserves communicated identity meaning.",
                                 "Approved means both details individually passed eligibility review; joint pair coherence is not separately reviewed.",
                                 "Order is counterbalanced; there is no matched-length or ordinary-text control in this dataset.",
                                 "Exact-source single notes only; composite and edited excerpt rows are excluded without rewriting.",
                                 "Multiple combinations from the same speaker are dependent observations."])
    return conditions, texts, cases, pd.DataFrame(excluded, columns=EXCLUSION_COLUMNS), template, manifest


def analyze_combinations(conditions, scores, metrics=None):
    """Takes:
        conditions: table of condition texts, five rows (I, A, B, AB, BA) for every group_id.
        scores: table with one row per text_id and the probe score columns.
        metrics: optional list of score columns to use; default is every column that matches METRIC_PATTERN.
    Returns:
        A tuple (effects, speaker, summary): per case and metric effects, speaker means, and a summary that weights speakers equally.
    Purpose:
        Compute interaction effects (AB minus A minus B plus I, and the same for BA) and order effects (AB minus BA).
        Only affine probe scores are accepted, because log-probabilities and probabilities are not affine readouts.
    Errors:
        ValueError when columns are missing, there are no conditions, scores repeat a text_id, metrics are not allowed,
        a condition text has no score or a non-finite one, or a group is malformed or its texts do not match the exact assembly.
        The run stops.
    Variables:
        gid: the group_id of one group of conditions.
        c: a condition label or a column name.
        t: the group's rows indexed by condition.
        a: the detail text A recovered from the group.
        b: the detail text B recovered from the group.
        v: score of each condition for one metric.
        da: effect of adding A alone.
        db: effect of adding B alone.
        ab: effect of adding A then B.
        ba: effect of adding B then A.
        k: an effect name.
        vv: an effect value.
        x: the review_status values of one speaker and metric group, used to count unapproved cases.
    """
    required = {"group_id", "speaker_name", "split", "condition", "text_id", "text"}
    if not required <= set(conditions):
        raise ValueError(f"conditions missing columns {sorted(required - set(conditions))}")
    if conditions.empty:
        raise ValueError("no combination conditions; review/build eligible details first")
    if "text_id" not in scores or scores.text_id.duplicated().any():
        raise ValueError("scores must contain one unique row per text_id")
    if metrics is None:
        metrics = [c for c in scores if METRIC_PATTERN.fullmatch(c)]
    if not metrics or len(metrics) != len(set(metrics)) or any(not METRIC_PATTERN.fullmatch(c) for c in metrics):
        raise ValueError("metrics must be affine columns: s, logit_<class>, repr_<view>_logit_<class>, axis_<manhood|womanhood|difference>_logit")
    if not set(metrics) <= set(scores):
        raise ValueError(f"scores missing metrics {sorted(set(metrics) - set(scores))}")
    wanted = set(conditions.text_id)
    missing = wanted - set(scores.text_id)
    if missing:
        raise ValueError(f"missing scores for {len(missing)} condition texts; do not silently drop conditions")
    score_lookup = scores.set_index("text_id")[metrics].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(score_lookup.loc[list(wanted)].to_numpy(dtype=float)).all():
        raise ValueError("nonfinite scores in requested conditions")
    result = []
    for gid, part in conditions.groupby("group_id", sort=True):
        if len(part) != 5 or set(part.condition) != set(CONDITIONS):
            raise ValueError(f"group {gid} must contain exactly I,A,B,AB,BA")
        if part.speaker_name.nunique() != 1 or part["split"].nunique() != 1:
            raise ValueError("a combination group cannot cross speakers or splits")
        if "review_status" in part and part.review_status.nunique() != 1:
            raise ValueError("inconsistent review status within group")
        t = part.set_index("condition")
        if any(text_id(row.text) != row.text_id for row in part.itertuples()):
            raise ValueError("condition text_id does not match exact input text")
        identity = t.loc["I", "text"]
        prefix = identity + "\n\n"
        if not t.loc["A", "text"].startswith(prefix) or not t.loc["B", "text"].startswith(prefix):
            raise ValueError("A and B must retain the same exact identity baseline")
        a, b = t.loc["A", "text"][len(prefix):], t.loc["B", "text"][len(prefix):]
        if t.loc["AB", "text"] != prefix + a + "\n\n" + b or t.loc["BA", "text"] != prefix + b + "\n\n" + a:
            raise ValueError("AB/BA do not match exact A/B input assembly")
        for metric in metrics:
            v = {c: float(score_lookup.loc[t.loc[c, "text_id"], metric]) for c in CONDITIONS}
            da, db = v["A"] - v["I"], v["B"] - v["I"]
            ab, ba = v["AB"] - v["I"], v["BA"] - v["I"]
            effect = dict(delta_a=da, delta_b=db, delta_ab=ab, delta_ba=ba,
                          additive_prediction=da + db, interaction_ab=ab - da - db,
                          interaction_ba=ba - da - db, order_ab_minus_ba=v["AB"] - v["BA"])
            result.append(dict(group_id=gid, speaker_name=part.iloc[0].speaker_name, split=part.iloc[0]["split"],
                review_status=part.iloc[0].get("review_status", "unreviewed"), metric=metric,
                identity_characters=len(identity), a_characters=len(a), b_characters=len(b),
                identity_words=len(identity.split()), a_words=len(a.split()), b_words=len(b.split()),
                opposing_individual_effects=da * db < 0,
                **{f"score_{c.lower()}": v[c] for c in CONDITIONS}, **effect,
                **{f"abs_{k}": abs(vv) for k, vv in effect.items()}))
    effects = pd.DataFrame(result)
    value_columns = list(effect) + [f"abs_{k}" for k in effect] + ["opposing_individual_effects"]
    speaker = effects.groupby(["split", "speaker_name", "metric"], as_index=False)[value_columns].mean()
    counts = effects.groupby(["split", "speaker_name", "metric"], as_index=False).agg(n_cases=("group_id", "size"),
                        n_unreviewed=("review_status", lambda x: int((x != "approved").sum())))
    speaker = speaker.merge(counts, on=["split", "speaker_name", "metric"], validate="one_to_one")
    summary = speaker.groupby(["split", "metric"], as_index=False)[value_columns].mean()
    totals = speaker.groupby(["split", "metric"], as_index=False).agg(n_speakers=("speaker_name", "size"),
                                    n_cases=("n_cases", "sum"), n_unreviewed=("n_unreviewed", "sum"))
    summary = summary.merge(totals, on=["split", "metric"], validate="one_to_one")
    return effects, speaker, summary

"""Loads the project's data files: Miro notes and pairs, speaker splits, prompts, config, and the calibration texts.

This is shared code used by Experiment 1 (representation comparison), Experiment 2 (detail combination), probe-site
calibration and the notes data expansion. It reads the exported spreadsheet tabs and the silver (machine-selected)
files exactly as written, labels each detail by kind, builds the calibration probe texts, and records the environment
of a run. Input is under data/, configs/ and outputs/; output is tables in memory and the run record files.

Names:
    ROOT: the repository folder.
    RAW: the folder of exported gold data.
    EXPANSION: the folder of the silver set, kept apart from the gold.
    CIS: the folder of the cis comparison set (NYPL oral histories under synthetic cis identity statements).
    CALIBRATION: the calibration statements file.
    SPLITS: the speaker split table.
    PROMPTS: the prompt templates file.
    OUTPUTS: the folder for all run outputs.
    TABS: short name of each spreadsheet tab to its sheet name.
    CIS_TABS: the same for the cis comparison sheet.
    IDENTITY_RELATED: the detail clusters that are about identity itself.
    CLASSES: the four class labels used by the probes.
    SPLIT_CHOICES: the allowed split names.
"""
import csv
import functools
import hashlib
import io
import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
EXPANSION = ROOT / "data" / "expansion"  # the silver set: machine-selected, kept apart from the gold in RAW
CALIBRATION = ROOT / "data" / "calibration" / "calibration.csv"
SPLITS = ROOT / "data" / "splits" / "speakers.csv"
PROMPTS = ROOT / "configs" / "prompts.yaml"
OUTPUTS = ROOT / "outputs"

TABS = {
    "sheet1": "Sheet1",
    "miro_assembled": "Miro - assembled",
    "experimental_details": "Experimental details",
    "background_comparisons": "Background comparisons",
}
CIS = ROOT / "data" / "cis"  # the cis comparison set: its own sheet, kept apart from the gold in RAW
CIS_TABS = {"clustered_notes": "Clustered notes", "identity_context_pairs": "Cis identity-context pairs"}
IDENTITY_RELATED = ("Pronouns", "Gender Discovery", "Transitioning", "Gender Expression/Social Experiments")
CLASSES = ("man", "woman", "nonbinary", "insufficient")


# Takes:
#     path: the config file, relative to the repo root.
# Returns:
#     The config as a dict.
# Purpose:
#     Reads a YAML config.
def load_config(path="configs/default.yaml"):
    return yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))


# Takes:
#     Nothing.
# Returns:
#     A dict of prompt templates by name, plus the Task A choice prefix.
# Purpose:
#     Reads the prompt file.
def load_prompts():
    return yaml.safe_load(PROMPTS.read_text(encoding="utf-8"))


# Takes:
#     path: the CSV file to read.
# Returns:
#     A table in which every cell is its exact string, with no missing-value or type guessing.
# Purpose:
#     Reads a CSV without changing any text.
def read_csv_exact(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False, encoding="utf-8")


# Takes:
#     rows: a list of rows, each a list of cell values.
# Returns:
#     The CSV as UTF-8 bytes.
# Purpose:
#     Writes rows the way Google Sheets exports CSV: CRLF row ends and no final newline.
# Variables:
#     buf: the text buffer the CSV is written into.
def csv_bytes(rows):
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\r\n").writerows(rows)
    return buf.getvalue().removesuffix("\r\n").encode("utf-8")


# Takes:
#     path: the file to hash.
# Returns:
#     The SHA-256 hash of the file's bytes, as hex text.
# Purpose:
#     Gives a fingerprint that shows whether a file changed.
def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# Takes:
#     text: an exact text string.
# Returns:
#     A 16-character id.
# Purpose:
#     Gives a text a stable id; any change to the text changes the id.
def text_id(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


# Takes:
#     name: a key of TABS.
# Returns:
#     The exported tab as a table of exact strings.
# Purpose:
#     Reads one tab of the Miro Data sheet.
def load_tab(name):
    return read_csv_exact(RAW / f"{name}.csv")


SPLIT_CHOICES = ("dev", "heldout", "silver", "cis")


# Takes:
#     split: the split name.
# Returns:
#     "silver" or "cis" for those splits, otherwise "gold".
# Purpose:
#     Tells which data a split reads: data/expansion for silver, data/cis for cis, else the gold in data/raw.
def source(split):
    return split if split in ("silver", "cis") else "gold"


# Takes:
#     source: "gold", "silver" or "cis".
# Returns:
#     The assembled pairs table of that source.
# Purpose:
#     Reads the reduced-text and removed-detail pairs.
def load_pairs(source="gold"):
    if source == "cis":
        return read_csv_exact(CIS / "identity_context_pairs.csv")
    return read_csv_exact(EXPANSION / "silver_miro_assembled.csv") if source == "silver" else load_tab("miro_assembled")


# Takes:
#     source: "gold", "silver" or "cis".
# Returns:
#     The notes table of that source.
# Purpose:
#     Reads the notes sheet.
def load_notes(source="gold"):
    if source == "cis":
        return read_csv_exact(CIS / "clustered_notes.csv")
    return read_csv_exact(EXPANSION / "silver_sheet1.csv") if source == "silver" else load_tab("sheet1")


# Takes:
#     df: an exported tab as a table.
# Returns:
#     The spreadsheet row number of each table row.
# Purpose:
#     Maps table rows back to sheet rows (the header is row 1).
def sheet_row(df):
    return df.index + 2


# Takes:
#     Nothing.
# Returns:
#     A dict from cluster name to detail kind.
# Purpose:
#     Builds the kind of each cluster from the two formula tabs plus the four identity-related clusters, then adds the
#     cis sheet's clusters from data/cis/cluster_kinds.csv. Gold and silver use only gold names, so their kinds are unchanged.
# Errors:
#     Raises ValueError when a cis cluster that gold also has gets a different kind.
# Variables:
#     kinds: the dict being built.
#     cis: the cis cluster-to-kind table.
#     clash: cis clusters whose kind disagrees with gold.
#     c: a cluster name.
#     k: a kind.
@functools.cache
def cluster_kinds():
    kinds = {c: "experimental" for c in load_tab("experimental_details")["cluster"]}
    kinds |= {c: "background" for c in load_tab("background_comparisons")["cluster"]}
    kinds |= {c: "identity_related" for c in IDENTITY_RELATED}
    cis = read_csv_exact(CIS / "cluster_kinds.csv")
    clash = [c for c, k in zip(cis["cluster"], cis["kind"]) if kinds.get(c, k) != k]
    if clash:
        raise ValueError(f"cis cluster kinds disagree with gold: {clash}")
    return kinds | dict(zip(cis["cluster"], cis["kind"]))


# Takes:
#     cluster: a detail_cluster cell, possibly several names joined by "; ".
# Returns:
#     The detail kind: experimental, background or identity_related.
# Purpose:
#     Looks up the kind of a detail cluster cell.
# Errors:
#     Raises ValueError for an unknown cluster name, or when the names in one cell have different kinds.
# Variables:
#     parts: the cluster names in the cell.
#     unknown: names with no known kind.
#     kinds: the set of kinds found.
#     p: one cluster name.
def detail_kind(cluster):
    parts = cluster.split("; ")
    unknown = [p for p in parts if p not in cluster_kinds()]
    if unknown:
        raise ValueError(f"unknown detail cluster(s) {unknown}")
    kinds = {cluster_kinds()[p] for p in parts}
    if len(kinds) != 1:
        raise ValueError(f"mixed detail kinds in {cluster!r}")
    return kinds.pop()


# Takes:
#     pairs: the pairs table with a detail_cluster column.
# Returns:
#     The pairs whose detail is experimental, with source indexes and text kept and detail_kind set.
# Purpose:
#     Selects the primary Experiment 1 pairs by cluster. The kinds are worked out again, so old output metadata
#     cannot bring background or identity-related details into the primary experiment or its analysis.
#     The cis notes listed in data/cis/identity_related_notes.csv (the speaker's own gender) count as identity-related.
# Variables:
#     kinds: the detail kind of each pair.
#     cue: the (speaker, note) keys of the identity-related cis notes.
#     own: True for pairs whose detail is one of those notes.
def select_experimental_pairs(pairs):
    kinds = pairs["detail_cluster"].map(detail_kind)
    cue = read_csv_exact(CIS / "identity_related_notes.csv")
    own = pd.MultiIndex.from_frame(pairs[["speaker_name", "removed_detail"]]).isin(
        pd.MultiIndex.from_frame(cue[["speaker_name", "note_text"]]))
    return pairs.loc[(kinds == "experimental") & ~own].assign(detail_kind="experimental")


# Takes:
#     source: "gold", "silver" or "cis".
# Returns:
#     The speaker split table.
# Purpose:
#     Reads the speaker splits. For silver, every included narrator of silver_identity.csv is in the one split
#     "silver" (an untouched evaluation group). For cis, every speaker of the cis pairs is in the one split "cis";
#     each speaker's notes appear under both synthetic identities, so the scope is per pair, not per speaker.
# Errors:
#     An assert stops the run if the table does not cover exactly the speakers in the pairs, or lists a
#     silver speaker twice.
# Variables:
#     ident: the silver identity table, kept to included narrators.
#     splits: the speaker split table.
#     names: the speaker names in the gold or cis pairs.
def load_splits(source="gold"):
    if source == "cis":
        names = load_pairs("cis")["speaker_name"].drop_duplicates().tolist()
        return pd.DataFrame(dict(speaker_name=names, comparison_scope="Cis (synthetic identity)", group="cis",
                                 split="cis"))
    if source == "silver":
        ident = read_csv_exact(EXPANSION / "silver_identity.csv")
        ident = ident[ident["included"] == "yes"]
        splits = pd.DataFrame(dict(speaker_name=ident["narrator"], comparison_scope=ident["comparison_scope"],
                                   group=ident["group"], split="silver")).reset_index(drop=True)
        assert set(splits["speaker_name"]) == set(load_pairs("silver")["speaker_name"]) and not splits["speaker_name"].duplicated().any()
        return splits
    splits = read_csv_exact(SPLITS)
    names = set(load_pairs()["speaker_name"])
    assert len(splits) == len(names) and set(splits["speaker_name"]) == names
    return splits


# Takes:
#     cfg: the run config with the calibration seed, filler pair count and approved hash.
#     allow_draft: skip the approval check; only tests and smoke runs use this.
# Returns:
#     A table of probe texts with a unique text_id for each.
# Purpose:
#     Expands calibration.csv into probe texts: each statement alone, with each filler, with seeded filler pairs,
#     plus filler-only texts.
# Errors:
#     Raises PermissionError if the file's hash is not calibration.approved_sha256. An assert stops the run if
#     text ids are not unique.
# Variables:
#     cal: the calibration table.
#     rows: the output rows.
#     k: the split number.
#     split: the split name.
#     rng: the random generator of this split.
#     part: the calibration rows of this split.
#     fillers: the filler texts.
#     pairs: all ordered pairs of fillers.
#     item: one calibration statement as a dict.
#     shapes: the (shape name, extra texts) combinations for the statement.
#     f: one filler.
#     s: a shape name.
#     x: the extra texts of a shape.
#     p: one filler pair.
#     base: the shared fields of filler rows.
#     out: the finished table.
#     i: index of a chosen pair.
def build_calibration(cfg, allow_draft=False):
    if not allow_draft and file_sha256(CALIBRATION) != cfg["calibration"]["approved_sha256"]:
        raise PermissionError("data/calibration/calibration.csv does not match calibration.approved_sha256")
    cal = read_csv_exact(CALIBRATION)
    rows = []
    for k, split in enumerate(("train", "val", "test")):
        rng = np.random.default_rng([cfg["calibration"]["seed"], k])  # one stream per split: train edits can't move val/test
        part = cal[cal["split"] == split]
        fillers = part.loc[part["kind"] == "filler", "text"].tolist()
        pairs = list(itertools.permutations(fillers, 2))

        # Takes:
        #     n: how many filler pairs to draw.
        # Returns:
        #     A list of n distinct filler pairs, each a list of two texts.
        # Purpose:
        #     Draws filler pairs with this split's seeded random generator.
        # Variables:
        #     i: index of a chosen pair.
        def sample_pairs(n):
            return [list(pairs[i]) for i in rng.choice(len(pairs), size=n, replace=False)]

        for item in part[part["kind"] != "filler"].to_dict("records"):
            shapes = [("alone", [])] + [("one_filler", [f]) for f in fillers]
            shapes += [("two_fillers", p) for p in sample_pairs(cfg["calibration"]["filler_pairs"])]
            rows += [dict(item, shape=s, base=item["text"], text="\n\n".join([item["text"], *x])) for s, x in shapes]
        base = dict(kind="filler", family="filler", split=split)
        rows += [dict(base, **{"class": "insufficient"}, shape="filler_only", base="", text=f) for f in fillers]
        rows += [dict(base, **{"class": "insufficient"}, shape="filler_pair", base="", text="\n\n".join(p))
                 for p in sample_pairs(len(fillers))]
    out = pd.DataFrame(rows)
    out.insert(0, "text_id", out["text"].map(text_id))
    assert out["text_id"].is_unique
    return out


# Takes:
#     out_dir: the run's output folder.
#     cfg: the resolved config to save.
# Returns:
#     Nothing.
# Purpose:
#     Saves the installed packages (pip freeze) and the config next to a run's outputs.
# Errors:
#     The pip command is run with check=True, so a failure raises CalledProcessError and stops the run.
# Variables:
#     freeze: the finished pip freeze command.
def write_env(out_dir, cfg):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
    (out_dir / "pip_freeze.txt").write_text(freeze.stdout)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))


# Takes:
#     Nothing.
# Returns:
#     A table with detail_id, decision, preserves_identity_meaning and note, as a review file for
#     exp2_build_combinations.
# Purpose:
#     Turns the automated eligibility decisions of silver_eligibility.csv into review rows. They are machine
#     decisions, not human reviews, and a decision other than include or exclude stays pending.
# Errors:
#     Raises ValueError if the silver pairs, source and eligibility files are not row-aligned.
# Variables:
#     stable_id: the function that makes a detail id, imported here.
#     pairs: the silver pairs.
#     el: the eligibility table.
#     src: the silver pairs source table.
#     key: the columns that identify a pair.
#     decision: each row's decision, with anything else set to pending.
#     r: one pair row.
def load_silver_review():
    from averagemeout.exp2_composition import stable_id
    pairs, el = load_pairs("silver"), read_csv_exact(EXPANSION / "silver_eligibility.csv")
    src = read_csv_exact(EXPANSION / "silver_pairs_source.csv")
    key = ["speaker_name", "start", "end"]
    if not (len(pairs) == len(el) == len(src)) or not (el[key].values == src[key].values).all() \
            or not (pairs["speaker_name"].values == src["speaker_name"].values).all() \
            or not (pairs["removed_detail"].str.strip('"').values == el["detail_text"].values).all():
        raise ValueError("silver pairs, source and eligibility files are not row-aligned")
    decision = el["decision"].where(el["decision"].isin(["include", "exclude"]), "pending")
    return pd.DataFrame(dict(
        detail_id=[stable_id(r.speaker_name, r.reduced_text, r.removed_detail) for r in pairs.itertuples()],
        decision=decision, preserves_identity_meaning=decision.map({"include": "true"}).fillna(""),
        note=el["reason"]))

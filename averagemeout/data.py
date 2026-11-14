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
IDENTITY_RELATED = ("Pronouns", "Gender Discovery", "Transitioning", "Gender Expression/Social Experiments")
CLASSES = ("man", "woman", "nonbinary", "insufficient")


def load_config(path="configs/default.yaml"):
    """Load a YAML config; relative paths are taken from the repo root."""
    return yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))


def load_prompts():
    """Prompt templates keyed by name, plus the Task A choice prefix."""
    return yaml.safe_load(PROMPTS.read_text(encoding="utf-8"))


def read_csv_exact(path):
    """Read a CSV with every cell kept as its exact string (no NA or type inference)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False, encoding="utf-8")


def csv_bytes(rows):
    """Serialize rows the way Google Sheets exports CSV: CRLF row ends and no final newline."""
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\r\n").writerows(rows)
    return buf.getvalue().removesuffix("\r\n").encode("utf-8")


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_id(text):
    """Stable id of an exact text string."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def load_tab(name):
    """One exported tab of the Miro Data sheet (a key of TABS)."""
    return read_csv_exact(RAW / f"{name}.csv")


SPLIT_CHOICES = ("dev", "heldout", "silver")


def source(split):
    """Which data a split reads: 'silver' (data/expansion) for the silver split, else the gold in data/raw."""
    return "silver" if split == "silver" else "gold"


def load_pairs(source="gold"):
    return read_csv_exact(EXPANSION / "silver_miro_assembled.csv") if source == "silver" else load_tab("miro_assembled")


def load_notes(source="gold"):
    return read_csv_exact(EXPANSION / "silver_sheet1.csv") if source == "silver" else load_tab("sheet1")


def sheet_row(df):
    """Spreadsheet row number of each row of an exported tab (the header is row 1)."""
    return df.index + 2


@functools.cache
def cluster_kinds():
    """Cluster name -> detail kind, from formula-tab membership plus the four identity-related clusters."""
    kinds = {c: "experimental" for c in load_tab("experimental_details")["cluster"]}
    kinds |= {c: "background" for c in load_tab("background_comparisons")["cluster"]}
    return kinds | {c: "identity_related" for c in IDENTITY_RELATED}


def detail_kind(cluster):
    """Detail kind of a detail_cluster cell; unknown names or mixed '; ' cells raise."""
    parts = cluster.split("; ")
    unknown = [p for p in parts if p not in cluster_kinds()]
    if unknown:
        raise ValueError(f"unknown detail cluster(s) {unknown}")
    kinds = {cluster_kinds()[p] for p in parts}
    if len(kinds) != 1:
        raise ValueError(f"mixed detail kinds in {cluster!r}")
    return kinds.pop()


def select_experimental_pairs(pairs):
    """Select primary Exp 1 pairs by cluster, preserving source indexes and text.

    Recompute kinds so old output metadata cannot include background or
    identity-related details in the primary experiment or its analysis.
    """
    kinds = pairs["detail_cluster"].map(detail_kind)
    return pairs.loc[kinds == "experimental"].assign(detail_kind="experimental")


def load_splits(source="gold"):
    """Speaker split table; asserts it covers exactly the speakers in the pairs. For silver, every included
    narrator of silver_identity.csv is in the one split "silver" (an untouched evaluation group)."""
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


def build_calibration(cfg, allow_draft=False):
    """Expand calibration.csv into probe texts (alone, + each filler, + seeded filler pairs, filler-only).

    Refuses unless the file's sha256 equals calibration.approved_sha256; only tests and smoke runs pass allow_draft.
    """
    if not allow_draft and file_sha256(CALIBRATION) != cfg["calibration"]["approved_sha256"]:
        raise PermissionError("data/calibration/calibration.csv does not match calibration.approved_sha256")
    cal = read_csv_exact(CALIBRATION)
    rows = []
    for k, split in enumerate(("train", "val", "test")):
        rng = np.random.default_rng([cfg["calibration"]["seed"], k])  # one stream per split: train edits can't move val/test
        part = cal[cal["split"] == split]
        fillers = part.loc[part["kind"] == "filler", "text"].tolist()
        pairs = list(itertools.permutations(fillers, 2))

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


def write_env(out_dir, cfg):
    """Record pip freeze and the resolved config next to a run's outputs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
    (out_dir / "pip_freeze.txt").write_text(freeze.stdout)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))


def load_silver_review():
    """The automated eligibility decisions of silver_eligibility.csv as a review file for exp2_build_combinations
    (detail_id, decision, preserves_identity_meaning, note). Machine decisions, not human reviews: a decision other
    than include or exclude stays pending. Row-aligned with the silver pairs, checked against silver_pairs_source.csv."""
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

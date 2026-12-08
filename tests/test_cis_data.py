"""Checks the cis comparison set in data/cis: the two exported tabs of the sheet "CSCI 618 Miro Data — Clustered Oral
Histories" and the two files that decide which notes enter the experiments (cluster_kinds.csv, identity_related_notes.csv).
The tests check the export hashes, that every pair is one identity statement, a blank line and one unchanged note, that
each note appears once under each synthetic identity, that every cluster has a kind that agrees with gold, and that
every excluded note exists. Nothing is written to disk.
Names:
    CIS: the cis data folder.
    RAW: the gold data folder (its formula tabs give the gold cluster kinds).
    IDENTITIES: the two synthetic identity statements and their comparison scopes.
    KINDS: the allowed detail kinds.
    N_EXCLUDED: the number of identity-related notes the owner confirmed (2026-12-07).
"""

from __future__ import annotations

import csv
import hashlib
from collections import Counter
from pathlib import Path

CIS = Path(__file__).resolve().parents[1] / "data" / "cis"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
IDENTITIES = {"I am a cisgender man.": "Cis male (sample)", "I am a cisgender woman.": "Cis female (sample)"}
KINDS = {"experimental", "background", "identity_related"}
N_EXCLUDED = 10


# Takes: path. Returns: one dict per CSV row (exact strings). Purpose: typed CSV reading. Errors: none. Variables: f.
def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# Checks that the exported tabs match SHA256SUMS.
def test_sha256sums() -> None:
    for line in (CIS / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((CIS / name).read_bytes()).hexdigest() == digest, name


# Checks that every pair is identity + blank line + one note, and that each note appears once under each identity.
def test_pairs_are_notes_under_both_identities() -> None:
    notes, pairs = read(CIS / "clustered_notes.csv"), read(CIS / "identity_context_pairs.csv")
    assert (len(notes), len(pairs)) == (227, 454)
    assert all(p["full_text"] == p["reduced_text"] + "\n\n" + p["removed_detail"] for p in pairs)
    assert all(IDENTITIES.get(p["reduced_text"]) == p["comparison_scope"] for p in pairs)
    seen = Counter((p["speaker_name"], p["removed_detail"], p["detail_cluster"], p["reduced_text"]) for p in pairs)
    expected = Counter((n["speaker_name"], n["note_text"], n["cluster"], i) for n in notes for i in IDENTITIES)
    assert seen == expected


# Checks that every cis cluster has one valid kind and that clusters gold also has keep gold's kind.
def test_cluster_kinds_cover_and_agree_with_gold() -> None:
    kinds = {r["cluster"]: r["kind"] for r in read(CIS / "cluster_kinds.csv")}
    assert set(kinds.values()) <= KINDS
    assert set(kinds) == {n["cluster"] for n in read(CIS / "clustered_notes.csv")}
    gold = {r["cluster"]: "experimental" for r in read(RAW / "experimental_details.csv")}
    gold |= {r["cluster"]: "background" for r in read(RAW / "background_comparisons.csv")}
    assert all(gold.get(c, k) == k for c, k in kinds.items())
    assert {c for c, k in kinds.items() if k == "background"} == {"Age", "Hometown", "Race"}


# Checks that every excluded identity-related note is an exact note of that speaker, listed once.
def test_identity_related_notes_exist() -> None:
    notes = {(n["speaker_name"], n["note_text"]) for n in read(CIS / "clustered_notes.csv")}
    listed = [(r["speaker_name"], r["note_text"]) for r in read(CIS / "identity_related_notes.csv")]
    assert len(listed) == len(set(listed)) == N_EXCLUDED
    assert set(listed) <= notes

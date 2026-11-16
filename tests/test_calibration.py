"""This file checks the calibration statement file data/calibration for Experiment 1 (representation comparison).
Calibration statements are the written statements on which the manhood and womanhood measurements are fitted, and each belongs to a split (train, val or test) and to a family of matched statements.
The tests check the file layout, the class and split counts, the filler and shape rules, the writing rules, that train statements borrow nothing from val or test, and that no statement is copied from the data sheet.
They also check that a changed file is refused until its hash is approved in the config.
Nothing is written to disk.
Names:
    CFG: the project config.
    RAW_CAL: the calibration file read exactly as written.
    CAL: the calibration table after the shapes (alone, one filler, two fillers) are built.
    ITEMS: the kinds of rows that carry a class label.
    PRONOUNS: regular expression for third-person pronouns.
    GENDER_WORDS: regular expression for words that carry gender.
"""

import re

import pytest

from averagemeout.data import CALIBRATION, CLASSES, build_calibration, file_sha256, load_config, load_notes, load_pairs, read_csv_exact

CFG = load_config()
RAW_CAL = read_csv_exact(CALIBRATION)
CAL = build_calibration(CFG, allow_draft=True)
ITEMS = ("statement", "indirect", "check")
PRONOUNS = r"\b(he|him|his|himself|she|her|hers|herself|they|them|their|theirs|themself|themselves)\b"
GENDER_WORDS = (r"\b(man|men|woman|women|guy|guys|girl|girls|boy|boys|male|female|trans|nonbinary|gender\w*|agender|"
                r"bigender|mom|dad|mother|father|sister|brother|aunt|uncle|son|daughter|wife|husband|bride|groom\w*|"
                r"bridesmaid|lady|gentleman|masculine|feminine|niece|nephew|grand\w+|girlfriend|boyfriend)\b")


def norm(text):
    """Takes:
        text: any text.
    Returns:
        The text in lower case with punctuation removed and spaces collapsed.
    Purpose:
        Puts texts in a common form so they can be compared.
    """
    text = re.sub(r"[^\w\s]", "", text.casefold().replace("\xa0", " "))
    return re.sub(r"\s+", " ", text).strip()


def grams(text, n=6):
    """Takes:
        text: any text.
        n: length of each word run.
    Returns:
        A set of all runs of n consecutive normalised words.
    Purpose:
        Finds shared word runs between two texts, to detect copying.
    Variables:
        w: the normalised words of the text.
        i: start position of a run.
    """
    w = norm(text).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def test_schema_and_classes():
    """Checks that the file has the expected columns, unique texts, valid splits and classes, and the four kinds of rows."""
    assert list(RAW_CAL.columns) == ["text", "kind", "class", "family", "split"]
    assert RAW_CAL["text"].is_unique and set(RAW_CAL["split"]) == {"train", "val", "test"}
    labeled = RAW_CAL["kind"].isin(ITEMS)
    assert RAW_CAL.loc[labeled, "class"].isin(CLASSES).all() and (RAW_CAL.loc[~labeled, "class"] == "").all()
    assert set(RAW_CAL["kind"]) == {*ITEMS, "reported", "filler"}


def test_families_have_every_class_twice_and_stay_in_one_split():
    """Checks that each family has every class twice and sits in a single split."""
    fam = RAW_CAL[RAW_CAL["kind"].isin(("statement", "indirect"))]
    for _, part in fam.groupby("family"):
        assert sorted(part["class"]) == sorted(CLASSES * 2) and part["split"].nunique() == 1


def test_split_contents():
    """Checks the kinds and counts of rows in the train, val and test splits."""
    train = RAW_CAL[RAW_CAL["split"] == "train"]
    assert set(train["kind"]) == {"statement", "indirect", "check", "filler"} and (train["kind"] == "indirect").sum() == 32
    assert train.loc[train["kind"] == "check", "family"].value_counts().to_dict() == {"other_person": 8, "self_other": 16}
    for split in ("val", "test"):
        part = RAW_CAL[RAW_CAL["split"] == split]
        assert (part["kind"] == "indirect").sum() == 8
        assert part.loc[part["kind"] == "check", "family"].value_counts().to_dict() == {"other_person": 3, "self_other": 3}
    assert set(RAW_CAL.loc[RAW_CAL["kind"] == "reported", "split"]) == {"test"}
    assert RAW_CAL.loc[RAW_CAL["kind"] == "filler", "split"].value_counts().to_dict() == {"train": 16, "val": 7, "test": 7}


def test_shapes_cover_every_class_and_filler():
    """Checks that every class appears in all three shapes in each split, that each filler is used with every class, and that fillers are labelled insufficient."""
    assert CAL["text_id"].is_unique
    for split, part in CAL.groupby("split"):
        items = part[part["kind"].isin(ITEMS)]
        for cls in CLASSES:
            assert set(items.loc[items["class"] == cls, "shape"]) == {"alone", "one_filler", "two_fillers"}
        fillers = RAW_CAL.loc[(RAW_CAL["split"] == split) & (RAW_CAL["kind"] == "filler"), "text"]
        one = items[items["shape"] == "one_filler"]
        for f in fillers:
            assert set(one.loc[one["text"].str.endswith("\n\n" + f), "class"]) == set(CLASSES)
        assert set(part.loc[part["kind"] == "filler", "class"]) == {"insufficient"}


def test_writing_rules():
    """Checks that statements follow the writing rules: no pronouns except in reported statements, no gender words and a set length in fillers, and no plain trans self-statement in train or val."""
    for _, row in RAW_CAL.iterrows():
        if row["kind"] != "reported":
            assert not re.search(PRONOUNS, norm(row["text"])), row["text"]
        if row["kind"] == "filler":
            assert not re.search(GENDER_WORDS, norm(row["text"])), row["text"]
            assert 5 <= len(norm(row["text"]).split()) <= 15, row["text"]
        if row["split"] in ("train", "val"):
            assert not re.search(r"\b(i am|im) (a )?trans\b", norm(row["text"])), row["text"]


def test_train_borrows_nothing_from_val_or_test():
    # Held-out nonbinary terms, the val/test role domains, and the relation nouns of their checks.
    """Checks that train statements do not use the held-out terms or role words kept for val and test."""
    held_out = (r"\b(agender|bigender|genderfluid|groomsman|bridesmaid|attendant|officiant|wedding|mom|dad|parent|"
                r"babysitter|teacher|school|coworker|neighbor|cousin|partner|brother|sister|roommate|teammate|aunt)\b")
    items = RAW_CAL[(RAW_CAL["split"] == "train") & (RAW_CAL["kind"] != "filler")]
    for text in items["text"]:
        assert not re.search(held_out, norm(text)), text


def test_no_text_copied_from_the_sheet():
    """Checks that no calibration text copies a speaker name, a reduced text, a long note or a six-word run from the data sheet."""
    pairs, notes = load_pairs(), load_notes()
    reduced = {norm(t) for t in pairs["reduced_text"]}
    long_notes = {norm(t) for t in [*pairs["removed_detail"], *notes["note_text"]] if len(norm(t).split()) >= 4}
    sheet_grams = set().union(*(grams(t) for t in [*notes["note_text"], *pairs["full_text"]]))
    names = {norm(n) for n in pairs["speaker_name"]}
    names |= {n.split()[0] for n in names if len(n.split()[0]) >= 3}
    for text in RAW_CAL["text"]:
        t = norm(text)
        assert not any(r in t for r in reduced), text
        assert not any(n in t for n in long_notes), text
        assert not grams(text) & sheet_grams, text
        assert not any(re.search(rf"\b{re.escape(n)}\b", t) for n in names), text


def test_approval_gate():
    """Checks that building the calibration fails with PermissionError for a wrong approved hash and works with the right one."""
    with pytest.raises(PermissionError):
        build_calibration(CFG | {"calibration": CFG["calibration"] | {"approved_sha256": "0" * 64}})
    approved = CFG | {"calibration": CFG["calibration"] | {"approved_sha256": file_sha256(CALIBRATION)}}
    assert build_calibration(approved)["text_id"].tolist() == CAL["text_id"].tolist()

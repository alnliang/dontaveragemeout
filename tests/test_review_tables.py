"""Checks how reviewed spreadsheets are written back to the data files, for Experiment 1, Experiment 2 and the notes data expansion.

This file checks the review tables script. It makes a copy of each data file in a temporary folder, writes a review
workbook, edits it like a reviewer, and checks that the answers go back to the right CSV files. It covers the detail
eligibility review (Experiment 2), the calibration and transfer statement review (Experiment 1) and the silver identity
choices (notes data expansion). It also checks that bad edits stop with SystemExit or an error and leave every file
unchanged. Real data files are only read.
"""
import importlib.util
import shutil

import pandas as pd
import pytest
from openpyxl import load_workbook

from averagemeout import collection as C
from averagemeout.data import read_csv_exact


def script(name):
    """Takes:
        name: file stem of a script inside the repository scripts folder.
    Returns:
        The loaded module object for that script.
    Purpose:
        Loads a script by path so its functions can be called in tests.
    Variables:
        spec: import spec built from the script path.
        module: the new module made from the spec and executed.
    """
    spec = importlib.util.spec_from_file_location(name, C.ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pending_copy(path, dest):
    """Takes:
        path: the eligibility CSV to copy.
        dest: where to write the copy.
    Returns:
        The dest path.
    Purpose:
        Writes a copy of an eligibility file as it was before the review, with every decision pending.
    Variables:
        d: the table read from path, then edited.
    """
    d = read_csv_exact(path)
    d["decision"], d["preserves_identity_meaning"] = "pending", ""
    d.to_csv(dest, index=False)
    return dest


def edit(path, title_start, changes):
    """Takes:
        path: the workbook file to edit and save.
        title_start: the start of the title of the tab to edit.
        changes: dict mapping (key column, key value, column) to the new cell value.
    Returns:
        Nothing.
    Purpose:
        Simulates a reviewer by setting cells in the matching tab of a workbook.
    Variables:
        wb: the open workbook.
        ws: the tab whose title starts with title_start.
        t: a tab title in the search.
        cols: maps each column name to its column number.
        c: a header cell of the first row.
        key_col: the column used to find the row.
        key: the value to find in that column.
        col: the column to change.
        value: the new cell value.
        row: the row number found.
        r: a candidate row number in the search.
    """
    wb = load_workbook(path)
    ws = next(wb[t] for t in wb.sheetnames if t.startswith(title_start))
    cols = {c.value: c.column for c in ws[1]}
    for (key_col, key, col), value in changes.items():
        row = next(r for r in range(2, ws.max_row + 1) if str(ws.cell(r, cols[key_col]).value) == str(key))
        ws.cell(row, cols[col]).value = value
    wb.save(path)


def test_eligibility_answers_go_back_to_the_annotation_files(tmp_path, monkeypatch):
    """Checks that reviewer answers in the eligibility workbook are written back to the annotation files and that an include without the identity-meaning answer stops with SystemExit."""
    rt = script("review_tables")
    elig = {}
    for title, path in rt.ELIG.items():
        elig[title] = pending_copy(path, tmp_path / path.name)
    monkeypatch.setattr(rt, "ELIG", elig)
    book = tmp_path / "eligibility.xlsx"
    rt.workbook(book, rt.ELIG_HOW, rt.eligibility_tables())
    ids = read_csv_exact(elig["Dev"])["detail_id"].tolist()
    edit(book, "Dev (", {("detail_id", ids[0], "decision"): "include", ("detail_id", ids[0], "preserves identity meaning"): "yes",
                         ("detail_id", ids[1], "decision"): "exclude", ("detail_id", ids[1], "note"): "names a drag show"})
    rt.apply_eligibility(book)
    d = read_csv_exact(elig["Dev"]).set_index("detail_id")
    assert d.loc[ids[0], ["decision", "preserves_identity_meaning"]].tolist() == ["include", "true"]
    assert d.loc[ids[1], ["decision", "note"]].tolist() == ["exclude", "names a drag show"]
    assert (d.drop(index=ids[:2])["decision"] == "pending").all()
    edit(book, "Dev (", {("detail_id", ids[2], "decision"): "include"})  # include without the yes
    with pytest.raises(SystemExit, match="preserves identity meaning"):
        rt.apply_eligibility(book)


def test_calibration_edits_are_validated_and_reworded_statements_get_new_ids(tmp_path, monkeypatch):
    """Checks that calibration edits are validated, that reworded statements get new ids, and that a bad review leaves the file unchanged."""
    rt = script("review_tables")
    cal = tmp_path / "identity_axes_draft.csv"
    shutil.copy(rt.CAL, cal)
    monkeypatch.setattr(rt, "CAL", cal)
    shutil.copy(rt.TRANSFER, tmp_path / "transfer.csv")
    monkeypatch.setattr(rt, "TRANSFER", tmp_path / "transfer.csv")
    book = tmp_path / "calibration.xlsx"
    rt.workbook(book, rt.CAL_HOW, rt.calibration_tables())
    c = read_csv_exact(cal)
    first = c.iloc[0]
    new = first["text"].replace("I identify", "I truly identify", 1)
    edit(book, "Calibration (", {("id", first["text_id"], "statement"): new,
                                 ("id", first["text_id"], "manhood evidence"): new,
                                 ("id", first["text_id"], "womanhood evidence"): new,
                                 **{("id", t, "review"): "approved" for t in c["text_id"]}})
    rt.apply_calibration(book)
    out = read_csv_exact(cal)
    assert set(out["review_status"]) == {"approved"} and out.loc[0, "text"] == new
    assert out.loc[0, "text_id"] != first["text_id"] and (out["text_id"].iloc[1:] == c["text_id"].iloc[1:]).all()
    gone = c[(c["target"] == "both") & (c["split"] == "test")]["text_id"]  # leaves a split without a target
    rt.workbook(book, rt.CAL_HOW, rt.calibration_tables())
    edit(book, "Calibration (", {("id", t, "review"): "excluded" for t in gone})
    before = cal.read_bytes()
    with pytest.raises(Exception):
        rt.apply_calibration(book)
    assert cal.read_bytes() == before and not (tmp_path / "identity_axes_draft.check.csv").exists()


def test_silver_identity_choices_become_exact_quoted_descriptions(tmp_path, monkeypatch):
    """Checks that silver identity choices become exact quoted descriptions found inside the narrator turns."""
    rt = script("review_tables")
    monkeypatch.setattr(rt, "SILVER_IDENTITY", tmp_path / "silver_identity.csv")
    book = tmp_path / "silver.xlsx"
    rt.workbook(book, rt.IDENTITY_HOW, rt.silver_identity_tables(), {"comparison scope": rt.SCOPES})
    tab = rt.read_tab(book, next(s for s in pd.ExcelFile(book).sheet_names if s.startswith("Identity statements (")))
    names = sorted(tab["narrator"].unique())
    assert len(names) == 31 and set(tab["option"]) >= {"1", "other", "none"}
    wb = load_workbook(book)
    ws = next(wb[t] for t in wb.sheetnames if t.startswith("Identity statements ("))
    cols = {c.value: c.column for c in ws[1]}
    first_quote = {}
    for r in range(2, ws.max_row + 1):
        n, opt = ws.cell(r, cols["narrator"]).value, str(ws.cell(r, cols["option"]).value)
        if n == names[0] and opt == "none" or n == names[1] and opt == "other" or \
                n not in names[:2] and opt == "1":
            ws.cell(r, cols["choose"]).value = "yes"
            ws.cell(r, cols["comparison scope"]).value = "" if opt == "none" else "Trans woman"
        if n == names[1] and opt == "other":
            s, e = C.narrator_turns(names[1])[0]
            pasted = C.transcript(names[1])[0][s:e].split(". ")[0]
            ws.cell(r, cols["quote"]).value = pasted
        if opt == "1":
            first_quote[n] = ws.cell(r, cols["quote"]).value
    wb.save(book)
    rt.apply_silver_identity(book)
    out = read_csv_exact(tmp_path / "silver_identity.csv").set_index("narrator")
    assert out.loc[names[0], "included"] == "no"
    assert out.loc[names[1], "identity_text"] == f'"{pasted}"'
    n = names[2]
    assert out.loc[n, ["identity_text", "identity_text_type", "comparison_scope", "included"]].tolist() == \
        [f'"{first_quote[n]}"', "Quoted", "Trans woman", "yes"]
    s, e = (int(x) for x in out.loc[n, "spans"].split("-"))
    assert C.transcript(n)[0][s:e] == first_quote[n] and C.in_narrator_turn(n, s, e)


def test_a_bad_held_out_tab_leaves_dev_unwritten(tmp_path, monkeypatch):
    """Checks that a bad held-out tab stops the run with SystemExit before the dev file is written."""
    rt = script("review_tables")
    elig = {}
    for title, path in rt.ELIG.items():
        elig[title] = pending_copy(path, tmp_path / path.name)
    monkeypatch.setattr(rt, "ELIG", elig)
    book = tmp_path / "eligibility.xlsx"
    rt.workbook(book, rt.ELIG_HOW, rt.eligibility_tables())
    dev, held = (read_csv_exact(elig[t])["detail_id"].tolist() for t in ("Dev", "Held-out"))
    before = elig["Dev"].read_bytes()
    edit(book, "Dev (", {("detail_id", dev[0], "decision"): "exclude"})
    edit(book, "Held-out (", {("detail_id", held[0], "decision"): "include"})  # no preserves = yes
    with pytest.raises(SystemExit):
        rt.apply_eligibility(book)
    assert elig["Dev"].read_bytes() == before


def test_silver_identity_refuses_edited_candidates_and_unknown_scopes(tmp_path, monkeypatch):
    """Checks that edited candidate text or an unknown comparison scope stops with SystemExit and writes no file."""
    rt = script("review_tables")
    monkeypatch.setattr(rt, "SILVER_IDENTITY", tmp_path / "silver_identity.csv")
    book = tmp_path / "silver.xlsx"
    rt.workbook(book, rt.IDENTITY_HOW, rt.silver_identity_tables(), {"comparison scope": rt.SCOPES})
    wb = load_workbook(book)
    ws = next(wb[t] for t in wb.sheetnames if t.startswith("Identity statements ("))
    cols = {c.value: c.column for c in ws[1]}
    first = {}
    for r in range(2, ws.max_row + 1):
        n, opt = ws.cell(r, cols["narrator"]).value, str(ws.cell(r, cols["option"]).value)
        if opt == "1" and n not in first:
            first[n] = r
            ws.cell(r, cols["choose"]).value = "yes"
            ws.cell(r, cols["comparison scope"]).value = "Trans woman"
    names = list(first)
    ws.cell(first[names[0]], cols["quote"]).value = "I am a woman"  # edited text
    ws.cell(first[names[1]], cols["comparison scope"]).value = "banana"
    wb.save(book)
    with pytest.raises(SystemExit) as err:
        rt.apply_silver_identity(book)
    assert f"{names[0]}: option 1 was edited" in str(err.value) and f"{names[1]}: set one comparison scope" in str(err.value)
    assert not (tmp_path / "silver_identity.csv").exists()


def test_transfer_tab_is_validated_with_the_calibration_and_written_with_it(tmp_path, monkeypatch):
    """Checks that the transfer tab is validated and written together with the calibration and that bad evidence stops with SystemExit and changes no file."""
    rt = script("review_tables")
    cal, tr = tmp_path / "identity_axes_draft.csv", tmp_path / "transfer.csv"
    shutil.copy(rt.CAL, cal)
    d = read_csv_exact(rt.TRANSFER)
    d["review_status"] = "pending"  # as drafted, before the review
    d.to_csv(tr, index=False)
    monkeypatch.setattr(rt, "CAL", cal)
    monkeypatch.setattr(rt, "TRANSFER", tr)
    book = tmp_path / "calibration.xlsx"
    rt.workbook(book, rt.CAL_HOW, rt.calibration_tables())
    t = read_csv_exact(tr)
    assert len(t) == 42 and set(t["review_status"]) == {"pending"}
    first = t.iloc[0]
    edit(book, "Transfer (", {("id", t["text_id"].iloc[1], "review"): "approved",
                              ("id", first["text_id"], "womanhood evidence"): "trans"})
    rt.apply_calibration(book)
    out = read_csv_exact(tr)
    assert out.loc[1, "review_status"] == "approved" and out.loc[0, "womanhood_evidence"] == "trans"
    before_c, before_t = cal.read_bytes(), tr.read_bytes()
    edit(book, "Transfer (", {("id", first["text_id"], "womanhood evidence"): "not in the statement"})
    with pytest.raises(SystemExit, match="exact text"):
        rt.apply_calibration(book)
    assert cal.read_bytes() == before_c and tr.read_bytes() == before_t
    edit(book, "Transfer (", {("id", first["text_id"], "womanhood evidence"): "trans woman",
                              ("id", first["text_id"], "womanhood relation"): "unspecified"})
    edit(book, "Transfer (", {("id", t["text_id"].iloc[2], "womanhood evidence"): ""})
    with pytest.raises(SystemExit, match="no evidence"):
        rt.apply_calibration(book)

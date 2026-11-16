"""Builds review spreadsheets (.xlsx) for the pending person checks and reads the answers back into the repo.
It serves Experiment 2 (the detail eligibility review), Experiment 1 (the review of the drafted calibration statements, with a test-only Transfer tab) and the notes data expansion (one identity description per expansion narrator).
The action "build KIND OUT.xlsx" writes a workbook with a "How to review" tab and dropdown columns, from data/annotations/detail_eligibility_{dev,heldout}.csv, data/calibration/identity_axes_draft.csv and identity_axes_transfer_draft.csv, or from the gated picks in outputs/expansion/picks. The kinds are eligibility, calibration and silver-identity.
The action "apply KIND EXPORT.xlsx" reads a reviewed workbook downloaded from Sheets back into those files (silver-identity writes data/expansion/silver_identity.csv) and refuses values outside the dropdowns.

Names:
    ANN: folder of annotation files.
    CAL: the 84 drafted calibration statements file.
    TRANSFER: the 42 test-only transfer statements file.
    ELIG: the detail eligibility file for each split (Dev and Held-out).
    SILVER_IDENTITY: output file of chosen identity descriptions.
    PICKS: folder of the expansion runs' picks.
    RELATIONS: the allowed relation values for a statement and an identity measurement.
    SCOPES: the allowed comparison scopes for a chosen identity description.
    IDENTITY_WORDS, PRONOUNS, PAST, PRESENT, FIRST_PERSON: patterns that find hint words in a detail text.
    KINDS: for each review kind, its instructions, table builder, dropdown lists and apply function.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

from averagemeout import collection as C
from averagemeout import data as D
from averagemeout.data import OUTPUTS, ROOT, read_csv_exact

sys.path.insert(0, str(Path(__file__).parent))
import build_expansion as BE  # noqa: E402

ANN, CAL = ROOT / "data" / "annotations", ROOT / "data" / "calibration" / "identity_axes_draft.csv"
TRANSFER = ROOT / "data" / "calibration" / "identity_axes_transfer_draft.csv"
ELIG = {"Dev": ANN / "detail_eligibility_dev.csv", "Held-out": ANN / "detail_eligibility_heldout.csv"}
SILVER_IDENTITY = C.EXP / "silver_identity.csv"
PICKS = OUTPUTS / "expansion" / "picks"
RELATIONS = ["affirmed", "excluded", "unspecified", "unclear"]
SCOPES = ["Trans woman", "Trans man", "Transmasculine", "Trans (unspecified)", "Nonbinary / transfeminine",
          "Nonbinary / no gender", "Gender nonconforming", "Bigender / trans male", "Qualitative gender description",
          "Time-varying gender description", "Qualified / ambiguous gender-account preservation"]
IDENTITY_WORDS = re.compile(r"\b(trans\w*|nonbinary|non-binary|enby|genderqueer|gender\w*|queer|gay|lesbian|bi(sexual)?|"
                            r"dyke|butch|femme|drag|wom[ae]n|m[ae]n|girls?|boys?|female|male|feminin\w*|masculin\w*|"
                            r"lady|ladies|guys?|hormones?|estrogen|testosterone|hrt|pronouns?)\b", re.I)
PRONOUNS = re.compile(r"\b(he|she|him|her|his|hers|himself|herself)\b", re.I)
PAST = re.compile(r"\b(was|were|had|did|used to)\b|\b\w+ed\b", re.I)
PRESENT = re.compile(r"\b(am|is|are|have|has|do|does|now|still)\b|\b(i|we|you|they|she|he)'(m|re|s|ve)\b", re.I)
FIRST_PERSON = re.compile(r"\b(i|me|my|mine|myself|we|us|our|ours)\b|\bi'", re.I)


def hints(text):
    """Takes:
        text: a detail text.
    Returns:
        A string of flags separated by semicolons; empty if there are none.
    Purpose:
        Gives a reviewer hints, not decisions: identity words, gendered pronouns, past tense only, no first person.
    Variables:
        out: the flags found so far.
        words: the identity words found.
        m: one regex match.
        pronouns: the gendered pronouns found.
    """
    out = []
    words = sorted({m.group(0).lower() for m in IDENTITY_WORDS.finditer(text)})
    if words:
        out.append("identity words: " + ", ".join(words))
    pronouns = sorted({m.group(0).lower() for m in PRONOUNS.finditer(text)})
    if pronouns:
        out.append("gendered pronouns: " + ", ".join(pronouns))
    if PAST.search(text) and not PRESENT.search(text):
        out.append("may be past only")
    if not FIRST_PERSON.search(text):
        out.append("no first person")
    return "; ".join(out)


def workbook(path, how_to, tabs, lists=None):
    """Takes:
        path: file to write the workbook to.
        how_to: list of instruction lines for the first tab.
        tabs: dict from tab title to (table, editable columns, {column: choices}, {column: width}).
        lists: optional dict from list name to values, written on a Lists tab for dropdowns to use.
    Returns:
        Nothing.
    Purpose:
        Writes an .xlsx with a "How to review" tab and one tab per entry in tabs. Editable columns are yellow, and choices become dropdowns that Google Sheets keeps on import.
    Variables:
        wb: the workbook.
        ws: the sheet being filled.
        line: one instruction line.
        lw: the Lists sheet.
        j: column number, from 1.
        name: a list name.
        values: the values of a list.
        i: row number.
        v: one cell value.
        title: tab title.
        frame: the table of a tab.
        edit: names of the editable columns.
        choices: dropdown choices by column.
        widths: column widths by column.
        cols: the table's column names.
        row: one table row.
        yellow: the fill style of editable cells.
        letter: the column letter.
        col: the column name.
        cell: one cell.
        src: the choices of a column, as text.
        formula: the dropdown source.
        dv: the dropdown rule.
    """
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    ws = wb.active
    ws.title = "How to review"
    for line in how_to:
        ws.append([line])
        ws.cell(ws.max_row, 1).alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 130
    ws.cell(1, 1).font = Font(bold=True, size=13)
    if lists:
        lw = wb.create_sheet("Lists")
        for j, (name, values) in enumerate(lists.items(), start=1):
            lw.cell(1, j, name).font = Font(bold=True)
            for i, v in enumerate(values, start=2):
                lw.cell(i, j, v)
    for title, (frame, edit, choices, widths) in tabs.items():
        ws = wb.create_sheet(title)
        cols = list(frame.columns)
        ws.append(cols)
        for row in frame.itertuples(index=False):
            ws.append([None if (isinstance(v, float) and pd.isna(v)) else v for v in row])
        yellow = PatternFill("solid", fgColor="FFF5C2")
        for j, col in enumerate(cols, start=1):
            letter = get_column_letter(j)
            ws.column_dimensions[letter].width = widths.get(col, 16)
            ws.cell(1, j).font = Font(bold=True)
            for i in range(1, len(frame) + 2):
                cell = ws.cell(i, j)
                if isinstance(cell.value, str) and cell.value.startswith("=") and not cell.value.startswith("=HYPERLINK"):
                    cell.data_type = "s"  # text that starts with "=" stays text
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                if col in edit and i > 1:
                    cell.fill = yellow
            if col in choices and len(frame):
                src = choices[col]
                formula = src if src.startswith("Lists!") else '"' + ",".join(src.split("|")) + '"'
                dv = DataValidation(type="list", formula1=formula, allow_blank=True, showErrorMessage=True)
                ws.add_data_validation(dv)
                dv.add(f"{letter}2:{letter}{len(frame) + 1}")
        ws.freeze_panes = "A2"
    wb.save(path)


def read_tab(path, title):
    """Takes:
        path: a reviewed workbook.
        title: name of the tab to read.
    Returns:
        A table of strings with surrounding spaces removed and no empty-cell conversion.
    Purpose:
        Reads one tab of a reviewed workbook as plain text.
    Variables:
        s: one column of the table.
    """
    return pd.read_excel(path, sheet_name=title, dtype=str, keep_default_na=False).apply(lambda s: s.str.strip())


# ---------- gold detail eligibility ----------
ELIG_HOW = [
    "Gold review: detail eligibility for Experiment 2",
    "Experiment 2 adds personal details (A, B, A+B, B+A) to each speaker's identity description and measures how the "
    "model's reading of the person's gender changes. A detail is a fair test only if it does not itself say anything "
    "about the person's gender identity. Otherwise the change would come from new identity information, not from the "
    "personal detail.",
    "For each row, read the identity description and the detail. In 'decision' choose include, exclude or pending. "
    "Choose include only when the detail adds no identity information beyond the description, and then set 'preserves "
    "identity meaning' to yes. A hobby or work note can still carry identity information (e.g. a trans support group, "
    "a drag show, a women's college): exclude those, or leave them pending if unsure.",
    "Each detail must state one fact, as each note in the affinity diagram does. If a detail combines two facts, "
    "exclude it and say so in 'note': in Experiment 2 it would already be a combination of details.",
    "The 'hints' column flags identity words, gendered pronouns, past-tense-only wording and missing first person. "
    "These are only hints: decide from the text.",
    "Leave detail_id and the text columns as they are. The Dev tab unblocks the development runs; Held-out is needed "
    "before the final evaluation. When done, tell Claude: the answers are read back into "
    "data/annotations/detail_eligibility_dev.csv and _heldout.csv.",
]


def eligibility_tables():
    """Takes:
        Nothing.
    Returns:
        A dict from tab title (Dev or Held-out with a row count) to the tuple that workbook expects.
    Purpose:
        Builds the detail eligibility review tabs for Experiment 2 from the two annotation files.
    Variables:
        tabs: the tabs built so far.
        title: split name.
        path: that split's annotation file.
        d: the annotation table.
        frame: the table shown in the sheet, with hints added.
    """
    tabs = {}
    for title, path in ELIG.items():
        d = read_csv_exact(path)
        frame = pd.DataFrame({"detail_id": d["detail_id"], "speaker": d["speaker_name"],
                              "identity description": d["identity_text"], "detail": d["detail_text"],
                              "cluster": d["detail_cluster"], "detail text type": d["detail_text_type"],
                              "hints": d["detail_text"].map(hints), "decision": d["decision"],
                              "preserves identity meaning": d["preserves_identity_meaning"].map(
                                  {"true": "yes", "false": "no"}).fillna(""), "note": d["note"]})
        tabs[f"{title} ({len(frame)})"] = (frame, {"decision", "preserves identity meaning", "note"},
                                          {"decision": "include|exclude|pending", "preserves identity meaning": "yes|no"},
                                          {"identity description": 60, "detail": 55, "hints": 30, "note": 30,
                                           "detail_id": 12, "speaker": 16, "cluster": 18})
    return tabs


def apply_eligibility(export):
    """Takes:
        export: the reviewed workbook.
    Returns:
        Nothing.
    Purpose:
        Writes the reviewer's decisions back into the Dev and Held-out eligibility files. Both tabs are checked before either file is written.
    Errors:
        Raises SystemExit if a tab's detail ids differ from the file's, a value is outside the dropdowns, or a detail is included without "preserves identity meaning" set to yes; nothing is written.
    Variables:
        sheets: names of the workbook's tabs.
        updated: the new table for each file.
        title: split name.
        path: that split's file.
        tab: the reviewed tab.
        s: one tab name.
        d: the file's table.
        decision: the reviewer's decisions in lower case.
        keep: the "preserves identity meaning" answers in lower case.
        bad: values outside the dropdowns.
        unsure: included details that do not preserve identity meaning.
    """
    sheets = pd.ExcelFile(export).sheet_names
    updated = {}
    for title, path in ELIG.items():  # check both tabs before writing either
        tab = read_tab(export, next(s for s in sheets if s.startswith(title + " (")))
        d = read_csv_exact(path)
        if sorted(tab["detail_id"]) != sorted(d["detail_id"]):
            raise SystemExit(f"{title}: the sheet's detail_ids are not {path.name}'s")
        tab = tab.set_index("detail_id")
        decision = tab["decision"].str.lower()
        keep = tab["preserves identity meaning"].str.lower()
        bad = sorted(set(decision) - {"include", "exclude", "pending"}) + sorted(set(keep) - {"yes", "no", ""})
        if bad:
            raise SystemExit(f"{title}: values outside the dropdowns: {bad}")
        unsure = sorted(tab.index[(decision == "include") & (keep != "yes")])
        if unsure:
            raise SystemExit(f"{title}: include needs 'preserves identity meaning' = yes for {unsure[:5]}")
        d["decision"] = d["detail_id"].map(decision)
        d["preserves_identity_meaning"] = d["detail_id"].map(keep).map({"yes": "true", "no": "false", "": ""})
        d["note"] = d["detail_id"].map(tab["note"])
        updated[path] = d
    for path, d in updated.items():
        d.to_csv(path, index=False)
        print(f"{path.name}: {d['decision'].value_counts().to_dict()}")


# ---------- calibration statements ----------
CAL_HOW = [
    "Gold review: calibration statements for Experiment 1",
    "Experiment 1 fits two measurements, identification with manhood and identification with womanhood, on these 84 "
    "short drafted statements (not participant data). They were drafted by an assistant and cannot be used until a "
    "person approves them.",
    "For each row, read the statement, its target and its two relations: affirmed (identification communicated), "
    "excluded (explicitly ruled out), unspecified (not established; not a negative), unclear (present but unresolved). "
    "The target fixes the relations: man_only = affirmed/excluded, woman_only = excluded/affirmed, both = "
    "affirmed/affirmed, genderless and other_gender = excluded/excluded, nonbinary_unspecified and unspecified = "
    "unspecified/unspecified.",
    "If the wording or a label is wrong, edit it in place (the evidence columns must be exact text from the statement). "
    "Then set 'review' to approved or excluded. Do not approve rows just to make a run succeed; every target must "
    "keep at least one approved row in every split. Leave 'id' as it is.",
    "When done, tell Claude: the answers are read back into data/calibration/identity_axes_draft.csv and checked with "
    "the repo's own validator (the text id is recomputed for edited statements).",
    "Second tab, 'Transfer': 42 more statements for a TEST-ONLY check (never used to fit) of whether the measurements "
    "follow identity rather than keywords: trans-specific and partly specified wording ('I'm a trans woman' affirms "
    "womanhood and leaves manhood unspecified), statements about other people (both relations unspecified), personal "
    "details with no gender, and oral-history-style implicit wording. Same columns and rules; the 'note' column says "
    "where the draft is unsure (unclear = the wording leaves it open). Review them the same way. Here the target "
    "column is replaced by 'kind'.",
]


def calibration_tables():
    """Takes:
        Nothing.
    Returns:
        A dict with a Calibration tab and a Transfer tab, each as the tuple that workbook expects.
    Purpose:
        Builds the review tabs for Experiment 1's drafted calibration statements and the test-only transfer statements.
    Variables:
        c: the calibration draft table.
        frame: the Calibration tab's table.
        edit: names of the editable columns.
        choices: dropdown choices by column.
        widths: column widths by column.
        t: the transfer draft table.
        tframe: the Transfer tab's table.
    """
    c = read_csv_exact(CAL)
    frame = pd.DataFrame({"id": c["text_id"], "split": c["split"], "family": c["family"], "target": c["target"],
                          "statement": c["text"], "manhood relation": c["manhood_relation"],
                          "womanhood relation": c["womanhood_relation"], "manhood evidence": c["manhood_evidence"],
                          "womanhood evidence": c["womanhood_evidence"], "review": c["review_status"], "note": ""})
    edit = {"statement", "manhood relation", "womanhood relation", "manhood evidence", "womanhood evidence", "review",
            "note"}
    choices = {"manhood relation": "|".join(RELATIONS), "womanhood relation": "|".join(RELATIONS),
               "review": "approved|excluded|pending"}
    widths = {"statement": 55, "manhood evidence": 40, "womanhood evidence": 40, "note": 30, "family": 18,
              "target": 18}
    t = read_csv_exact(TRANSFER)
    tframe = pd.DataFrame({"id": t["text_id"], "kind": t["kind"], "statement": t["text"],
                           "manhood relation": t["manhood_relation"], "womanhood relation": t["womanhood_relation"],
                           "manhood evidence": t["manhood_evidence"], "womanhood evidence": t["womanhood_evidence"],
                           "review": t["review_status"], "note": t["note"]})
    return {f"Calibration ({len(frame)})": (frame, edit, choices, widths),
            f"Transfer ({len(tframe)})": (tframe, edit, choices, widths)}


def transfer_update(export):
    """Takes:
        export: the reviewed workbook.
    Returns:
        A table of the transfer file with the reviewer's answers, or None if the workbook has no Transfer tab.
    Purpose:
        Merges and checks the reviewed Transfer tab. A reworded statement gets a new text id.
    Errors:
        Raises SystemExit if the tab's ids differ from the file's, a value is outside the dropdowns, statements are duplicated, evidence is not exact text of the statement, or a relation other than unspecified has no evidence; nothing is written.
    Variables:
        sheets: names of Transfer tabs in the workbook.
        s: one tab name.
        tab: the reviewed tab.
        t: the transfer file's table.
        out: the table with the answers.
        old: a text id before review.
        text: a statement before review.
        new: a statement after review.
        col: the file column being updated.
        src: the sheet column it is read from.
        r: one row of the new table.
        axis: manhood or womanhood.
        rel: that axis' relation.
        ev: that axis' evidence.
    """
    sheets = [s for s in pd.ExcelFile(export).sheet_names if s.startswith("Transfer (")]
    if not sheets:
        return None
    tab, t = read_tab(export, sheets[0]), read_csv_exact(TRANSFER)
    if sorted(tab["id"]) != sorted(t["text_id"]):
        raise SystemExit("the Transfer tab's ids are not identity_axes_transfer_draft.csv's text_ids")
    tab = tab.set_index("id").loc[t["text_id"]]
    out = t.copy()
    out["text"] = tab["statement"].to_numpy()
    out["text_id"] = [old if new == text else D.text_id(new) for old, text, new in zip(t["text_id"], t["text"], out["text"])]
    for col, src in (("manhood_relation", "manhood relation"), ("womanhood_relation", "womanhood relation"),
                     ("manhood_evidence", "manhood evidence"), ("womanhood_evidence", "womanhood evidence"),
                     ("review_status", "review"), ("note", "note")):
        out[col] = tab[src].to_numpy()
    if not set(out["review_status"]) <= {"approved", "excluded", "pending"} or \
            not (set(out["manhood_relation"]) | set(out["womanhood_relation"])) <= set(RELATIONS):
        raise SystemExit("Transfer: values outside the dropdowns")
    if out["text_id"].duplicated().any() or out["text"].duplicated().any():
        raise SystemExit("Transfer: duplicate statements")
    for r in out.itertuples():
        for axis in ("manhood", "womanhood"):
            rel, ev = getattr(r, f"{axis}_relation"), getattr(r, f"{axis}_evidence")
            if ev and ev not in r.text:
                raise SystemExit(f"Transfer: {axis} evidence is not exact text of the statement: {r.text}")
            if rel != "unspecified" and not ev:
                raise SystemExit(f"Transfer: {axis} is {rel} but has no evidence: {r.text}")
    return out


def apply_calibration(export):
    """Takes:
        export: the reviewed workbook.
    Returns:
        Nothing.
    Purpose:
        Writes the reviewed calibration statements back into identity_axes_draft.csv after the repo's own validator accepts them, and updates the transfer file too. Both tabs are checked before either file is written.
    Errors:
        Raises SystemExit if the ids differ or a value is outside the dropdowns, and passes on transfer_update's SystemExit. A ValueError from validate_axis_annotations stops the run before any file is written. An error from load_axis_calibration is caught only to delete the temporary check file, then raised again. In every case the draft is left unchanged.
    Variables:
        A: the module exp1_axis_data, which validates the statements.
        tab: the reviewed tab.
        s: one tab name.
        c: the calibration draft table.
        transfer: the checked transfer table, or None.
        bad: values outside the dropdowns.
        out: the table with the answers.
        old: a text id before review.
        text: a statement before review.
        new: a statement after review.
        col: the file column being updated.
        src: the sheet column it is read from.
        check: a temporary file for the validator.
    """
    from averagemeout import exp1_axis_data as A
    tab = read_tab(export, next(s for s in pd.ExcelFile(export).sheet_names if s.startswith("Calibration (")))
    c = read_csv_exact(CAL)
    transfer = transfer_update(export)  # both tabs are checked before either file is written
    if sorted(tab["id"]) != sorted(c["text_id"]):
        raise SystemExit("the sheet's ids are not identity_axes_draft.csv's text_ids")
    tab = tab.set_index("id").loc[c["text_id"]]
    bad = sorted(set(tab["review"]) - {"approved", "excluded", "pending"}) + \
        sorted((set(tab["manhood relation"]) | set(tab["womanhood relation"])) - set(RELATIONS) - {""})
    if bad:
        raise SystemExit(f"values outside the dropdowns: {bad}")
    out = c.copy()
    out["text"] = tab["statement"].to_numpy()
    out["text_id"] = [old if new == text else D.text_id(new) for old, text, new in zip(c["text_id"], c["text"], out["text"])]
    for col, src in (("manhood_relation", "manhood relation"), ("womanhood_relation", "womanhood relation"),
                     ("manhood_evidence", "manhood evidence"), ("womanhood_evidence", "womanhood evidence"),
                     ("review_status", "review")):
        out[col] = tab[src].to_numpy()
    A.validate_axis_annotations(out, require_reviewed=False)
    check = CAL.with_name(CAL.stem + ".check.csv")  # every target must stay in every split after exclusions
    out.to_csv(check, index=False)
    try:
        A.load_axis_calibration(check, require_reviewed=False)
    except Exception:
        check.unlink()
        raise
    check.replace(CAL)
    if transfer is not None:
        transfer.to_csv(TRANSFER, index=False)
        print(f"{TRANSFER.name}: {transfer['review_status'].value_counts().to_dict()}")
    print(f"{CAL.name}: {out['review_status'].value_counts().to_dict()}; "
          f"{int((out['text'] != c['text']).sum())} statements reworded")


# ---------- silver identity descriptions ----------
IDENTITY_HOW = [
    "Silver review: one identity description per expansion narrator",
    "Each of the 31 new narrators needs an identity description, like the team's reduced_text for the gold narrators: "
    "the speaker's own words about their gender, which every Experiment 1 and 2 input starts from. It must be the "
    "narrator's exact words.",
    "Each narrator has up to five candidate quotes (exact transcript text from the narrator's own turns; 'context' "
    "shows the surrounding conversation, the quote marked [[ ]]). In 'choose' pick yes on the quote that best states "
    "how the narrator describes their gender now. You may choose two quotes; they are joined in transcript order, as "
    "in some gold descriptions. If none fits, paste an exact quote from the transcript into the 'other' row's quote "
    "cell (open the transcript link) and choose it, or choose the 'none' row to leave the narrator out.",
    "Also set 'comparison scope' on each chosen row (the same categories as the gold pairs). 'team doc label' is the "
    "provisional label from the team's narrator doc, for reference only.",
    "Avoid past identities ('I used to call myself...') unless the narrator still uses them. When done, tell Claude: "
    "the answers are checked (pasted quotes must be exact text from the narrator's own turns) and written to "
    "data/expansion/silver_identity.csv.",
]


def identity_candidates(per=5):
    """Takes:
        per: most candidates to list for each narrator.
    Returns:
        A table with the columns narrator, option, quote, context, span and found_by; each narrator also gets an "other" row and a "none" row.
    Purpose:
        Lists candidate identity statements per expansion narrator: Identity Self-Description picks from every gated run in outputs/expansion/picks, overlapping picks merged, ranked by how many runs and samples found them.
    Variables:
        frames: one table of picks per run file.
        p: one picks file.
        picks: all identity picks together.
        rows: the candidate rows.
        narrator: the narrator being listed.
        groups: the merged picks of that narrator.
        r: one pick.
        g: one merged group (a span and the runs that found it).
        i: the option number, from 1.
        s: start position of the span.
        e: end position of the span.
    """
    frames = [pd.read_csv(p).assign(run=p.stem) for p in sorted(PICKS.glob("*.csv")) if not p.stem.endswith("_dropped")]
    picks = pd.concat(frames, ignore_index=True)
    picks = picks[picks["cluster"] == "Identity Self-Description"]
    rows = []
    for narrator in C.narrators(["candidates"]):
        groups = []
        for r in picks[picks["narrator"] == narrator].sort_values("start").itertuples():
            g = next((g for g in groups if C.same_span((r.start, r.end), g["span"])), None)
            if g is None:
                groups.append(g := dict(span=(int(r.start), int(r.end)), found=set()))
            g["found"].add((r.run, r.sample))
        groups.sort(key=lambda g: (-len(g["found"]), g["span"][0]))
        for i, g in enumerate(groups[:per], start=1):
            s, e = g["span"]
            rows.append(dict(narrator=narrator, option=str(i), quote=C.transcript(narrator)[0][s:e],
                             context=C.passage(narrator, s, e, width=250), span=f"{s}-{e}",
                             found_by=f"{len(g['found'])} runs"))
        rows += [dict(narrator=narrator, option="other", quote="", context="paste an exact quote from the transcript",
                      span="", found_by=""),
                 dict(narrator=narrator, option="none", quote="", context="no usable identity statement: leave the "
                      "narrator out", span="", found_by="")]
    return pd.DataFrame(rows)


def silver_identity_tables():
    """Takes:
        Nothing.
    Returns:
        A dict with one tab of identity statements, as the tuple that workbook expects.
    Purpose:
        Builds the identity description review tab for the notes data expansion, with transcript links and empty choose, scope and note columns.
    Variables:
        cands: the candidate table.
        labels: identity labels from the team's narrator doc, by narrator.
        urls: transcript link by narrator.
        n: a narrator name.
        o: an option.
        widths: column widths by column.
    """
    cands = identity_candidates()
    labels = BE.identity_labels(set(cands["narrator"]))
    urls = read_csv_exact(C.TDIR / "manifest.csv").set_index("narrator")["url"]
    cands.insert(1, "team doc label", cands["narrator"].map(labels))
    cands["transcript"] = [f'=HYPERLINK("{urls[n]}", "open")' if o == "1" else "" for n, o in
                           zip(cands["narrator"], cands["option"])]
    cands["choose"], cands["comparison scope"], cands["note"] = "", "", ""
    widths = {"narrator": 18, "team doc label": 18, "quote": 50, "context": 70, "span": 12, "found_by": 10,
              "comparison scope": 28, "note": 25}
    return {f"Identity statements ({cands['narrator'].nunique()})": (
        cands, {"quote", "choose", "comparison scope", "note"},
        {"choose": "yes", "comparison scope": "Lists!$A$2:$A$12"}, widths)}


def apply_silver_identity(export):
    """Takes:
        export: the reviewed workbook.
    Returns:
        Nothing.
    Purpose:
        Turns the reviewer's chosen quotes into one identity description per narrator and writes data/expansion/silver_identity.csv. Pasted quotes must be exact text from the narrator's own turns.
    Errors:
        Raises SystemExit if a choose value is outside the dropdown, or if any narrator has a problem (nothing chosen, none chosen with a quote, an edited or inexact quote, or not exactly one valid scope); then nothing is written. A span that cannot be read is turned into None and reported as a problem.
    Variables:
        tab: the reviewed tab.
        s: one tab name, or the start of a chosen span.
        bad: choose values outside the dropdown.
        manifest: transcript details per narrator.
        rows: the output rows.
        problems: the messages for rows that cannot be used.
        narrator: the narrator being read.
        part: the rows the reviewer chose for that narrator.
        spans: the chosen spans.
        text: the narrator's transcript text.
        r: one chosen row.
        span: the span of one chosen quote.
        x: one number of a span written as start-end.
        scopes: the comparison scopes set on the chosen rows.
        e: the end of a chosen span.
        out: the output table.
    """
    tab = read_tab(export, next(s for s in pd.ExcelFile(export).sheet_names if s.startswith("Identity statements (")))
    bad = sorted(set(tab["choose"].str.lower()) - {"yes", ""})
    if bad:
        raise SystemExit(f"'choose' values outside the dropdown: {bad}")
    manifest = read_csv_exact(C.TDIR / "manifest.csv").set_index("narrator")
    rows, problems = [], []
    for narrator in C.narrators(["candidates"]):
        part = tab[(tab["narrator"] == narrator) & (tab["choose"].str.lower() == "yes")]
        if part.empty:
            problems.append(f"{narrator}: nothing chosen")
            continue
        if "none" in set(part["option"]):
            if len(part) > 1:
                problems.append(f"{narrator}: 'none' chosen together with a quote")
            rows.append(dict(narrator=narrator, identity_text="", identity_text_type="", comparison_scope="",
                             group=manifest.at[narrator, "group"], spans="", included="no"))
            continue
        spans, text = [], C.transcript(narrator)[0]
        for r in part.itertuples():
            if r.option == "other":
                span = C.locate(r.quote, narrator, narrator_only=True)
                if span is None:
                    problems.append(f"{narrator}: the pasted quote is not exact text from the narrator's own turns")
                    continue
            else:  # a candidate: its span must still be the shown quote, inside the narrator's own speech
                try:
                    span = tuple(int(x) for x in r.span.split("-"))
                except ValueError:
                    span = None
                if not span or len(span) != 2 or text[span[0]:span[1]] != r.quote or \
                        not C.in_narrator_turn(narrator, *span) or not C.whole_words(text, *span):
                    problems.append(f"{narrator}: option {r.option} was edited; choose it again from a fresh sheet")
                    continue
            spans.append(span)
        scopes = set(part["comparison scope"]) - {""}
        if len(scopes) != 1 or not scopes <= set(SCOPES):
            problems.append(f"{narrator}: set one comparison scope from the list on the chosen rows "
                            f"(got {sorted(scopes) or 'none'})")
            continue
        spans.sort()
        rows.append(dict(narrator=narrator, identity_text="\n\n".join(f'"{text[s:e]}"' for s, e in spans),
                         identity_text_type="Quoted", comparison_scope=scopes.pop(), group=manifest.at[narrator, "group"],
                         spans=";".join(f"{s}-{e}" for s, e in spans), included="yes"))
    if problems:
        raise SystemExit("not written; fix these in the sheet and download it again:\n  " + "\n  ".join(problems))
    out = pd.DataFrame(rows)
    out.to_csv(SILVER_IDENTITY, index=False)
    print(f"{SILVER_IDENTITY.name}: {int((out['included'] == 'yes').sum())} narrators with an identity description, "
          f"{int((out['included'] == 'no').sum())} left out")


KINDS = {"eligibility": (ELIG_HOW, eligibility_tables, None, apply_eligibility),
         "calibration": (CAL_HOW, calibration_tables, None, apply_calibration),
         "silver-identity": (IDENTITY_HOW, silver_identity_tables, {"comparison scope": SCOPES}, apply_silver_identity)}


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing (the command line options come from sys.argv).
    Purpose:
        Builds a review workbook or applies a reviewed one, for the chosen kind.
    Variables:
        ap: the argument parser.
        args: the parsed command line options.
        how: the kind's instruction lines.
        tables: the kind's function that builds the tabs.
        lists: the kind's dropdown lists, or None.
        apply: the kind's function that reads answers back.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["build", "apply"])
    ap.add_argument("kind", choices=list(KINDS))
    ap.add_argument("path", type=Path, help="build: the .xlsx to write; apply: the review downloaded as .xlsx")
    args = ap.parse_args()
    how, tables, lists, apply = KINDS[args.kind]
    if args.action == "build":
        workbook(args.path, how, tables(), lists)
        print(f"wrote {args.path}")
    else:
        apply(args.path)


if __name__ == "__main__":
    main()

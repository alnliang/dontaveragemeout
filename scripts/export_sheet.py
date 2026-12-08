"""Converts the CSCI 618 Miro Data .xlsx download into exact per-tab CSV files (cell values only, no comments).
This is a shared data step: the hand-picked notes it produces feed Experiment 1, Experiment 2 and the notes data expansion.
Input: the .xlsx path given on the command line, and --set: gold (the CSCI 618 Miro Data sheet, default) or cis (the cis comparison sheet).
Output: one CSV per tab and SHA256SUMS in data/raw (gold) or data/cis (cis), or in a temporary folder if that folder already exists, in which case it compares against its SHA256SUMS and exits with 1 if they differ.
It reads the XML inside the .xlsx directly and stops on anything that a verbatim export cannot represent.
Names:
    M: the XML namespace of spreadsheet tags.
    R: the XML namespace of relationship attributes.
    ESCAPE: pattern for _xHHHH_ escape codes in cell text."""
import argparse
import hashlib
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from averagemeout.data import CIS, CIS_TABS, RAW, TABS, csv_bytes

M = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
ESCAPE = re.compile(r"_x[0-9A-Fa-f]{4}_")


# Takes:
#     ref: a spreadsheet cell reference, column letters followed by the row number.
# Returns:
#     The zero-based column index as an int.
# Purpose:
#     Turns the letters of a cell reference into a column number.
# Variables:
#     n: the running column number.
#     ch: one column letter.
def column(ref):
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group():
        n = n * 26 + ord(ch) - 64
    return n - 1


# Takes:
#     data: the raw XML bytes of one part of the file.
#     part: its name inside the .xlsx, for messages.
# Returns:
#     Nothing.
# Purpose:
#     Stops on carriage returns in the XML body, because the parser would silently normalize them.
# Errors:
#     Stops with SystemExit when a carriage return is found.
# Variables:
#     body: the XML after the declaration line.
def check_raw(data, part):
    body = data.split(b"?>", 1)[-1].lstrip()
    if b"\r" in body or re.search(rb"&#(13|x0*d);", body, re.IGNORECASE):
        raise SystemExit(f"{part}: carriage return in cell data needs a manual decision")


# Takes:
#     z: the open .xlsx zip file.
# Returns:
#     A list of strings, the shared-string table.
# Purpose:
#     Reads every text item of plain and rich-text entries, skipping phonetic runs.
# Variables:
#     out: the strings found.
#     si: one shared-string entry.
#     parts: the text pieces of that entry.
#     node: a child of the entry.
#     t: a text node of a rich-text run.
def shared_strings(z):
    out = []
    for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(M + "si"):
        parts = []
        for node in si:
            if node.tag == M + "t":
                parts.append(node.text or "")
            elif node.tag == M + "r":
                parts += [t.text or "" for t in node.findall(M + "t")]
        out.append("".join(parts))
    return out


# Takes:
#     z: the open .xlsx zip file.
#     part: the worksheet's name inside the file.
#     shared: the shared-string table.
# Returns:
#     A list of rows, each a list of strings padded to the header width.
# Purpose:
#     Reads one worksheet as text. Trailing rows with no values (formatted but empty) are dropped, as Google's own CSV export does.
# Errors:
#     Stops with SystemExit when rows are not contiguous, a cell type is unsupported, a cell has a carriage return or an _xHHHH_ escape, or a row is wider than the header.
# Variables:
#     rows: the rows read so far.
#     row: one row element.
#     cells: the cell values of one row by column index.
#     c: one cell element.
#     v: the cell's value element.
#     t: the cell's type code.
#     value: the cell's text.
#     i: a column index.
#     r: one finished row.
#     width: the number of header columns.
def read_tab(z, part, shared):
    rows = []
    for row in ET.fromstring(z.read(part)).iter(M + "row"):
        if int(row.get("r")) != len(rows) + 1:
            raise SystemExit(f"{part}: rows are not contiguous at r={row.get('r')}")
        cells = {}
        for c in row.findall(M + "c"):
            v, t = c.find(M + "v"), c.get("t")
            if v is None:
                value = ""
            elif t == "s":
                value = shared[int(v.text)]
            elif t == "str":
                value = v.text or ""
            else:
                raise SystemExit(f"{part} {c.get('r')}: unsupported cell type {t!r}")
            if "\r" in value or ESCAPE.search(value):
                raise SystemExit(f"{part} {c.get('r')}: CR or _xHHHH_ escape needs a manual decision")
            cells[column(c.get("r"))] = value
        rows.append([cells.get(i, "") for i in range(max(cells) + 1)] if cells else [])
    while rows and not any(rows[-1]):
        rows.pop()
    width = len(rows[0])
    if any(len(r) > width for r in rows):
        raise SystemExit(f"{part}: a row is wider than the header")
    return [r + [""] * (width - len(r)) for r in rows]


# Takes:
#     Nothing.
# Returns:
#     Nothing.
# Purpose:
#     Reads the command line and exports every tab to CSV, then prints where it wrote and whether the result matches the stored checksums.
# Errors:
#     The checks in check_raw and read_tab stop the run with SystemExit; it exits with 1 when the export differs from the stored SHA256SUMS.
# Variables:
#     ap: the argument parser.
#     args: the parsed command line.
#     out: the folder of the chosen sheet (data/raw or data/cis).
#     tabs: short name to sheet name for the chosen sheet.
#     z: the open .xlsx zip file.
#     rels: relationship id to file target.
#     r: one relationship entry.
#     parts: sheet name to its file name inside the .xlsx.
#     s: one sheet entry.
#     k: a sheet name.
#     v: a file name.
#     shared: the shared-string table.
#     files: output file name to its CSV bytes.
#     sums: the SHA256SUMS text.
#     b: the bytes of one file.
#     target: the output folder.
#     same: True if the checksums match the stored ones.
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("xlsx", type=Path)
    ap.add_argument("--set", choices=("gold", "cis"), default="gold")
    args = ap.parse_args()
    out, tabs = (CIS, CIS_TABS) if args.set == "cis" else (RAW, TABS)
    z = zipfile.ZipFile(args.xlsx)
    rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    parts = {s.get("name"): rels[s.get(R + "id")] for s in ET.fromstring(z.read("xl/workbook.xml")).iter(M + "sheet")}
    parts = {k: v.lstrip("/") if v.startswith("/") else "xl/" + v for k, v in parts.items()}
    for part in ["xl/sharedStrings.xml", *(parts[name] for name in tabs.values())]:
        check_raw(z.read(part), part)
    shared = shared_strings(z)
    files = {f"{key}.csv": csv_bytes(read_tab(z, parts[name], shared)) for key, name in tabs.items()}
    sums = "".join(f"{hashlib.sha256(b).hexdigest()}  {name}\n" for name, b in sorted(files.items()))
    target = out if not out.exists() else Path(tempfile.mkdtemp(prefix="miro_export_"))
    target.mkdir(parents=True, exist_ok=True)
    for name, b in files.items():
        (target / name).write_bytes(b)
    (target / "SHA256SUMS").write_text(sums)
    if target == out:
        print(f"wrote {out}")
    else:
        same = (out / "SHA256SUMS").read_text() == sums
        print(f"wrote {target}; {'matches' if same else 'DIFFERS FROM'} {out}/SHA256SUMS")
        sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()

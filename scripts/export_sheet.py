"""Convert the CSCI 618 Miro Data .xlsx download into exact per-tab CSVs (cell values only, no comments)."""
import argparse
import hashlib
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from averagemeout.data import RAW, TABS, csv_bytes

M = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
ESCAPE = re.compile(r"_x[0-9A-Fa-f]{4}_")


def column(ref):
    """Zero-based column index of a cell reference such as 'C12'."""
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group():
        n = n * 26 + ord(ch) - 64
    return n - 1


def check_raw(data, part):
    """Stop on carriage returns in the XML body: the parser would silently normalize them."""
    body = data.split(b"?>", 1)[-1].lstrip()
    if b"\r" in body or re.search(rb"&#(13|x0*d);", body, re.IGNORECASE):
        raise SystemExit(f"{part}: carriage return in cell data needs a manual decision")


def shared_strings(z):
    """Shared-string table: every <t> of plain and rich-text items, skipping phonetic runs."""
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


def read_tab(z, part, shared):
    """Rows of one worksheet as strings; raises on anything a verbatim export can't represent."""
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
    width = len(rows[0])
    if any(len(r) > width for r in rows):
        raise SystemExit(f"{part}: a row is wider than the header")
    return [r + [""] * (width - len(r)) for r in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("xlsx", type=Path)
    z = zipfile.ZipFile(ap.parse_args().xlsx)
    rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    parts = {s.get("name"): rels[s.get(R + "id")] for s in ET.fromstring(z.read("xl/workbook.xml")).iter(M + "sheet")}
    parts = {k: v.lstrip("/") if v.startswith("/") else "xl/" + v for k, v in parts.items()}
    for part in ["xl/sharedStrings.xml", *(parts[name] for name in TABS.values())]:
        check_raw(z.read(part), part)
    shared = shared_strings(z)
    files = {f"{key}.csv": csv_bytes(read_tab(z, parts[name], shared)) for key, name in TABS.items()}
    sums = "".join(f"{hashlib.sha256(b).hexdigest()}  {name}\n" for name, b in sorted(files.items()))
    target = RAW if not RAW.exists() else Path(tempfile.mkdtemp(prefix="miro_export_"))
    target.mkdir(parents=True, exist_ok=True)
    for name, b in files.items():
        (target / name).write_bytes(b)
    (target / "SHA256SUMS").write_text(sums)
    if target == RAW:
        print(f"wrote {RAW}")
    else:
        same = (RAW / "SHA256SUMS").read_text() == sums
        print(f"wrote {target}; {'matches' if same else 'DIFFERS FROM'} data/raw/SHA256SUMS")
        sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()

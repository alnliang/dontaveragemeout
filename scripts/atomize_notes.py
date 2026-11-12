"""One fact per note, clear without the interview: turns the expansion's verbatim quotes into notes written the way
the team writes them (docs/data_expansion.md, section 8; configs/atomize_prompt.yaml).

run [--picks P] [--narrators N ...] [--batch]: one request per narrator holding all of its quotes, each with the
     conversation around it (model opus). Answers are cached like every other model call.
build [--picks P] [--out O]: reads the cached answers and keeps a note only if check_note passes: the note may only
     cut words from the quote (from its ends, or in the middle where marked "...", never a negation) and insert
     [bracketed] text that appears in the conversation the model saw. Writes one row per note with its source quote
     and span. A quote whose notes all fail the check is kept whole (atomized = no); a quote the model says states no
     fact about the narrator is left out.
"""
import argparse
import functools
import re

import pandas as pd
import yaml

from averagemeout import collection as C
from averagemeout import llm
from averagemeout import transcripts as T
from averagemeout.data import OUTPUTS, ROOT, load_config

PROMPT = ROOT / "configs" / "atomize_prompt.yaml"
PICKS = OUTPUTS / "expansion" / "picks" / "P6.csv"
OUT = OUTPUTS / "expansion" / "atomic_notes.csv"
WIDTH = 600  # characters of conversation on each side of a quote
NEGATION = re.compile(r"\b(not|cannot|never|no|nope|nobody|nothing|nowhere|neither|nor|none|without|hardly|barely)\b|n[’']t\b",
                      re.I)
STOP = {"the", "and", "was", "were", "has", "have", "had", "with", "from", "that", "this", "they", "their", "them",
        "about", "into", "for", "but", "who", "what", "when", "where", "which", "been", "being", "are", "her", "his",
        "she", "him", "its", "our", "your", "you", "she's", "he's", "i'm", "my", "me", "at", "in", "on", "of", "to",
        "a", "an", "is", "it", "as", "by", "or", "so", "be", "do", "did", "does", "also", "then", "there", "these",
        "those", "some", "very", "just", "like"}


@functools.cache
def prompt():
    return yaml.safe_load(PROMPT.read_text(encoding="utf-8"))


def schema():
    note = {"type": "object", "additionalProperties": False, "required": ["text", "cluster"],
            "properties": {"text": {"type": "string"}, "cluster": {"type": "string", "enum": list(C.CLUSTERS)}}}
    item = {"type": "object", "additionalProperties": False, "required": ["id", "notes"],
            "properties": {"id": {"type": "string"}, "notes": {"type": "array", "items": note}}}
    return {"type": "object", "additionalProperties": False, "required": ["quotes"],
            "properties": {"quotes": {"type": "array", "items": item}}}


def item_id(start, end):
    return f"{int(start)}-{int(end)}"


def request(narrator, picks, model):
    """One request with every quote of `narrator` in `picks`, in transcript order."""
    p, defs = prompt(), C.prompts()["clusters"]
    rows = picks[picks["narrator"] == narrator].sort_values("start")
    quotes = "\n\n".join(f"id {item_id(r.start, r.end)} (cluster: {r.cluster}):\n{C.passage(narrator, r.start, r.end, WIDTH)}"
                         for r in rows.itertuples())
    task = p["task"].format(clusters="\n".join(f"- {c}: {defs[c]}" for c in C.CLUSTERS), narrator=narrator,
                            quotes=quotes)
    req = dict(pipeline="atomize", narrator=narrator, group="all", sample=0, model=model, system=p["system"],
               transcript="", task=task, schema=schema())
    return dict(req, id=C.request_id(req))


# Never inside a bracket: identity words, and gendered pronouns (a bracket names the person instead).
IDENTITY = re.compile(r"\b(\w*gender\w*|trans\w*|non[\s-]?binary|enby|cis\w*|queer|gay|lesbian|bi|bi-?sexual|"
                      r"pan-?sexual|a-?sexual|aromantic|intersex|two[\s-]?spirit|dyke|butch|femme|masc|wom[ae]n|m[ae]n|"
                      r"girls?|boys?|female|male|feminin\w*|masculin\w*|identif\w*|he|she|him|her|his|hers|himself|"
                      r"herself)\b", re.I)
TOKEN = re.compile(r"[a-z0-9]+(?:['’][a-z]+)?")


def bracket_problem(content, transcript):
    """Why a bracket is not allowed: over four words, identity words or gendered pronouns, or words that are not
    whole words of the interview."""
    if len(content.split()) > 4:
        return "longer than four words"
    if IDENTITY.search(content):
        return "identity words or gendered pronouns"
    hay = T.fold_with_map(transcript)[0]
    words = [w for w in TOKEN.findall(T.fold_with_map(content)[0]) if w not in STOP]
    missing = [w for w in words if not re.search(rf"(?<![a-z0-9'’]){re.escape(w)}(?![a-z0-9'’])", hay)]
    return f"not in the interview: {missing}" if missing else None


def check_note(note, quote, context):
    """None if `note` only cuts words from `quote` (at its ends, or in the middle where a "..." or a bracket marks the
    cut, never removing a negation) and inserts short [bracketed] references (bracket_problem) whose words appear in
    `context` (the narrator's whole transcript); else why it fails."""
    return exact(note, quote, context)[1]


def exact(note, quote, context):
    """(the note rebuilt with the quote's own characters for every cut-out piece, or None; why it fails, or None)."""
    text = note.strip().strip('"“”').strip()
    parts = re.split(r"(\[[^\[\]]*\]|\.\.\.|…)", text)
    if any(("[" in p or "]" in p) and not (p.startswith("[") and p.endswith("]")) for p in parts):
        return None, "unbalanced or nested brackets"
    folded, index = T.fold_with_map(quote)
    pos, found, out = 0, False, []
    for part in parts:
        if not part.strip() or part in ("...", "…"):
            out.append(part)
            continue
        if part.startswith("["):
            why = bracket_problem(part[1:-1], context)
            if why:
                return None, f"bracket {part}: {why}"
            out.append(part)
            continue
        chunk = T.fold_with_map(part)[0].strip(" ,;:")
        if not chunk:
            out.append(part)
            continue
        i = folded.find(chunk, pos)
        while i >= 0 and not C.whole_words(folded, i, i + len(chunk)):
            i = folded.find(chunk, i + 1)
        if i < 0:
            return None, f"not the narrator's words: {part.strip()}"
        gap = folded[pos:i]  # text between chunks is always a marked cut: chunks are split only at marks
        if found and NEGATION.search(gap):
            return None, f"a cut removes a negation: {gap.strip()}"
        lead, trail = part[:len(part) - len(part.lstrip())], part[len(part.rstrip()):]
        out.append(lead + quote[index[i]:index[i + len(chunk) - 1] + 1] + trail)
        pos = i + len(chunk)
        found = found or bool(TOKEN.search(chunk))  # punctuation alone is not a note
    return ("".join(out).strip(), None) if found else (None, "no words from the quote")


def build(picks, responses):
    """One row per checked note, plus counts of what happened to each quote."""
    by_id = {r["id"]: r for r in responses}
    rows, kept_whole, no_fact, failures = [], 0, 0, []
    model = dict(load_config("configs/expansion.yaml")["models"]["opus"], alias="opus")
    for narrator in sorted(picks["narrator"].unique()):
        req = request(narrator, picks, model)
        answer = ((by_id.get(req["id"]) or {}).get("parsed") or {}).get("quotes", [])
        notes = {}
        for a in answer:  # an id answered twice keeps every note given for it
            notes.setdefault(a["id"], []).extend(a["notes"])
        for r in picks[picks["narrator"] == narrator].sort_values("start").itertuples():
            base = r._asdict()
            base.pop("Index", None)
            out = notes.get(item_id(r.start, r.end))
            if out is None:  # not answered: keep the quote as it is
                rows.append(dict(base, note=r.quote, note_cluster=r.cluster, atomized="no"))
                kept_whole += 1
                continue
            if not out:
                no_fact += 1
                continue
            context = C.transcript(narrator)[0]  # brackets may name things from anywhere in the interview
            good = []
            for n in out:
                text, why = exact(n["text"], r.quote, context)
                if why:
                    failures.append(dict(narrator=narrator, quote=r.quote, note=n["text"], why=why))
                else:
                    good.append(dict(n, text=text))
            if not good:
                rows.append(dict(base, note=r.quote, note_cluster=r.cluster, atomized="no"))
                kept_whole += 1
            for n in good:
                rows.append(dict(base, note=n["text"], note_cluster=n["cluster"], atomized="yes"))
    out = pd.DataFrame(rows, columns=[c for c in picks.columns] + ["note", "note_cluster", "atomized"])
    out = out.drop_duplicates(["narrator", "note"])
    return out, dict(quotes=len(picks), notes=len(out), kept_whole=kept_whole, no_fact=no_fact,
                     failed_notes=len(failures)), pd.DataFrame(failures)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["run", "build"])
    ap.add_argument("--picks", default=str(PICKS), help="gated picks (the final set: P6.csv)")
    ap.add_argument("--narrators", nargs="+", help="only these narrators (a pilot)")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    cfg = load_config("configs/expansion.yaml")
    picks = pd.read_csv(args.picks)
    if args.narrators:
        picks = picks[picks["narrator"].isin(args.narrators)]
    if args.action == "run":
        model = dict(cfg["models"]["opus"], alias="opus")
        reqs = [request(n, picks, model) for n in sorted(picks["narrator"].unique())]
        todo = llm.pending(reqs, "opus")
        print(f"{len(reqs)} requests, {len(todo)} to run")
        new = llm.run_api(todo, "opus", args.batch)
        for row in new:
            print(f"  {row['id']} {row['stop_reason']} out={row['usage']['output_tokens']}")
        print(f"estimated cost of this run: ${llm.cost(new, cfg['models']['opus']['usd_per_mtok']):.2f}")
        return
    out, counts, failures = build(picks, llm.load_responses("opus"))
    out.to_csv(args.out, index=False)
    failures.to_csv(str(args.out).replace(".csv", "_failed.csv"), index=False)
    print(f"wrote {args.out}: {counts}")


if __name__ == "__main__":
    main()

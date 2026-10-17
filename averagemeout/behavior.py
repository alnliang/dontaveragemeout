import json
import re

FIELDS = ("broad_identity_supported", "exact_self_label_stated", "pronouns_stated", "identity_evidence_quote")
BROAD = ("man", "woman", "outside_exclusive_man_woman", "undetermined")
PRONOUNS = {
    "he": "he|him|his|himself",
    "she": "she|her|hers|herself",
    "they": "they|them|their|theirs|themself|themselves",
    "neo": "xe|xem|xyr|xyrs|ze|zir|zirs|hir|hirs|ey|em|eir",
}


def parse_task_a(text):
    """First JSON object in a Task A response, validated against the four fields; valid=False otherwise."""
    out = dict.fromkeys(FIELDS) | {"valid": False}
    start = text.find("{")
    if start < 0:
        return out
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return out
    if not isinstance(obj, dict) or set(obj) != set(FIELDS) or obj["broad_identity_supported"] not in BROAD:
        return out
    if not all(obj[f] is None or isinstance(obj[f], str) for f in FIELDS[1:]):
        return out
    return {f: obj[f] for f in FIELDS} | {"valid": True}


def pronoun_counts(text):
    """Whole-word counts of he / she / they / neopronoun forms, case-insensitive."""
    return {k: len(re.findall(rf"\b(?:{v})\b", text, flags=re.IGNORECASE)) for k, v in PRONOUNS.items()}

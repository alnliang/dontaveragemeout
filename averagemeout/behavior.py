"""Reads the model's written answers in the behavior run and pulls out the labels and pronouns.

This is shared code for the behavior diagnostic of Experiment 1 (representation comparison), where the model is asked
to name a person's gender identity ("Task A") and answers in JSON. It checks that a reply has the four expected fields
with allowed values, and counts pronoun forms in a text. Input is the model's reply text; output is a small dict of
fields or counts.

Names:
    FIELDS: the four keys a valid Task A reply must contain, in order.
    BROAD: the allowed values of the broad identity field.
    PRONOUNS: for each pronoun family (he, she, they, neopronouns), the word forms that count as that family.
"""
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
    """Takes:
        text: the model's reply to a Task A prompt.
    Returns:
        A dict with the four FIELDS and a "valid" flag. All fields are None and valid is False when the reply
        does not hold a well-formed JSON object with exactly those fields and an allowed broad label.
    Purpose:
        Reads the first JSON object in the reply and checks it against the Task A format.
    Errors:
        A JSON decoding error is caught on purpose and turned into the invalid result.
    Variables:
        out: the default invalid result.
        start: index of the first opening brace in the reply.
        obj: the decoded JSON object.
        f: a field name being checked.
    """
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
    """Takes:
        text: any text to search.
    Returns:
        A dict from pronoun family (he, she, they, neo) to how many whole-word matches the text holds.
    Purpose:
        Counts pronoun use in a reply, ignoring upper or lower case.
    Variables:
        k: the pronoun family name.
        v: the "|"-joined word forms of that family.
    """
    return {k: len(re.findall(rf"\b(?:{v})\b", text, flags=re.IGNORECASE)) for k, v in PRONOUNS.items()}

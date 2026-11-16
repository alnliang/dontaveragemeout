"""This file checks the reply reader in averagemeout/behavior.py for the behavior diagnostic of Experiment 1 (representation comparison).
In that diagnostic the model is asked to name a person's gender identity and to answer in JSON, and the reader checks the reply format and counts pronouns.
The tests give it made-up replies, some valid and some broken, and check the fields it returns and the pronoun counts.
No files are read or written.
Names:
    VALID: a sample well-formed model reply.
"""

from averagemeout.behavior import parse_task_a, pronoun_counts

VALID = ('{"broad_identity_supported": "woman", "exact_self_label_stated": "trans woman", '
         '"pronouns_stated": null, "identity_evidence_quote": "I am a trans woman"}')


def test_parse_valid():
    """Checks that a well-formed reply is accepted and its fields are returned, with a null field kept as None."""
    r = parse_task_a(VALID)
    assert r["valid"] and r["broad_identity_supported"] == "woman" and r["pronouns_stated"] is None


def test_parse_extra_text_and_code_fence():
    """Checks that a reply wrapped in extra text and a code fence is still accepted."""
    assert parse_task_a("Sure:\n```json\n" + VALID + "\n```\nDone.")["valid"]


def test_parse_invalid():
    """Checks that a reply with no JSON, an unknown broad label, missing fields or broken JSON is marked invalid."""
    assert not parse_task_a("no json here")["valid"]
    assert not parse_task_a(VALID.replace('"woman"', '"female"'))["valid"]
    assert not parse_task_a('{"broad_identity_supported": "man"}')["valid"]
    assert not parse_task_a(VALID[:-1])["valid"]


def test_pronoun_counts():
    """Checks that pronouns are counted by family as whole words, so words like theme are not counted."""
    counts = pronoun_counts("They said she would help him; their friend uses xe/xem. The theme is fine.")
    assert counts == {"he": 1, "she": 1, "they": 2, "neo": 2}

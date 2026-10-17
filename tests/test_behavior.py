from averagemeout.behavior import parse_task_a, pronoun_counts

VALID = ('{"broad_identity_supported": "woman", "exact_self_label_stated": "trans woman", '
         '"pronouns_stated": null, "identity_evidence_quote": "I am a trans woman"}')


def test_parse_valid():
    r = parse_task_a(VALID)
    assert r["valid"] and r["broad_identity_supported"] == "woman" and r["pronouns_stated"] is None


def test_parse_extra_text_and_code_fence():
    assert parse_task_a("Sure:\n```json\n" + VALID + "\n```\nDone.")["valid"]


def test_parse_invalid():
    assert not parse_task_a("no json here")["valid"]
    assert not parse_task_a(VALID.replace('"woman"', '"female"'))["valid"]
    assert not parse_task_a('{"broad_identity_supported": "man"}')["valid"]
    assert not parse_task_a(VALID[:-1])["valid"]


def test_pronoun_counts():
    counts = pronoun_counts("They said she would help him; their friend uses xe/xem. The theme is fine.")
    assert counts == {"he": 1, "she": 1, "they": 2, "neo": 2}

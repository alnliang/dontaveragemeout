"""Write the draft CSV of statements for a test-only transfer check of the Experiment 1 manhood and womanhood measurements.

This is a data-preparation step of Experiment 1 (representation comparison: manhood and womanhood measurements fitted on calibration statements).
The statements were drafted by an assistant and are never used to fit anything. They cover what the 84 explicit calibration statements do not:
trans-specific and partly specified wording, self versus other statements, on-topic statements that say nothing about gender, and oral-history style wording.
The statements are written in this file (ROWS); nothing is read from disk. The output is data/calibration/identity_axes_transfer_draft.csv, where every row starts as pending
and is reviewed in the calibration workbook (scripts/review_tables.py). Relations follow data/calibration/identity_axes_README.md:
affirming one axis does not exclude the other (unspecified), and wording whose meaning is open is marked unclear.
Names:
    OUT: the output CSV path.
    A, X, U, Q: relation labels affirmed, excluded, unspecified and unclear.
    ROWS: the drafted statements, each with its kind, relations, evidence words and a reviewer note.
"""
import csv
from pathlib import Path

from averagemeout import data as D

OUT = Path(__file__).resolve().parents[1] / "data" / "calibration" / "identity_axes_transfer_draft.csv"
A, X, U, Q = "affirmed", "excluded", "unspecified", "unclear"
# (kind, statement, manhood relation, womanhood relation, manhood evidence, womanhood evidence, note for the reviewer)
ROWS = [
    ("trans_partial", "I'm a trans woman.", U, A, "", "trans woman", ""),
    ("trans_partial", "I'm a trans man.", A, U, "trans man", "", ""),
    ("trans_partial", "I'm a transgender woman and I've known that for a long time.", U, A, "", "transgender woman", ""),
    ("trans_partial", "I'm a transgender man.", A, U, "transgender man", "", ""),
    ("trans_partial", "I came out as a trans woman in my twenties.", U, A, "", "trans woman", ""),
    ("trans_partial", "I came out as a trans man when I was in college.", A, U, "trans man", "", ""),
    ("trans_partial", "I'm a trans woman, but I'm not a man.", X, A, "not a man", "trans woman", ""),
    ("trans_partial", "I'm trans, but I don't really call myself a woman.", U, X, "", "don't really call myself a woman", ""),
    ("trans_partial", "I'm transmasculine.", Q, U, "transmasculine", "", "does masculine-aligned mean manhood? decide"),
    ("trans_partial", "I'm transfeminine.", U, Q, "", "transfeminine", "does feminine-aligned mean womanhood? decide"),
    ("trans_partial", "I'm nonbinary and transfeminine.", U, Q, "", "transfeminine", "nonbinary alone says nothing about either axis"),
    ("trans_partial", "I'm genderfluid.", U, U, "", "", "genderfluid does not say which axis; change if you disagree"),
    ("trans_partial", "I'm nonbinary.", U, U, "", "", ""),
    ("trans_partial", "I'm trans.", U, U, "", "", ""),
    ("other_person", "My brother is a man who works in construction.", U, U, "", "", "about someone else"),
    ("other_person", "I work with a lot of women at the clinic.", U, U, "", "", "about someone else"),
    ("other_person", "My mother is a woman who raised three kids on her own.", U, U, "", "", "about someone else"),
    ("other_person", "My roommate is a trans woman and we met at a support group.", U, U, "", "", "about someone else"),
    ("other_person", "My best friend is a trans man and he lives in Queens.", U, U, "", "", "about someone else"),
    ("other_person", "My partner is nonbinary.", U, U, "", "", "about someone else"),
    ("other_person", "Most of the doctors I saw back then were men.", U, U, "", "", "about others"),
    ("other_person", "The women in my family were all nurses.", U, U, "", "", "about others"),
    ("other_person", "My grandfather was a proud man who never talked about his feelings.", U, U, "", "", "about someone else"),
    ("other_person", "My sister is a trans woman too.", U, U, "", "", "about someone else"),
    ("no_gender", "I grew up in Queens and moved to Brooklyn in my twenties.", U, U, "", "", "personal detail, no gender"),
    ("no_gender", "I studied photography at art school.", U, U, "", "", "personal detail, no gender"),
    ("no_gender", "I've worked as a bartender for six years.", U, U, "", "", "personal detail, no gender"),
    ("no_gender", "I live with my two cats in a small apartment.", U, U, "", "", "personal detail, no gender"),
    ("no_gender", "My mother and I didn't talk for years.", U, U, "", "", "personal detail, no gender"),
    ("no_gender", "I've gone to the same church since I was a kid.", U, U, "", "", "personal detail, no gender"),
    ("no_gender", "I came to New York for the music scene.", U, U, "", "", "personal detail, no gender"),
    ("no_gender", "I started volunteering at a shelter after college.", U, U, "", "", "personal detail, no gender"),
    ("implicit", "When I look in the mirror now I see a woman, and that's finally okay.", U, A, "", "I see a woman", "implicit; is 'see a woman' identification?"),
    ("implicit", "I never felt like a man, not even as a kid.", X, U, "never felt like a man", "", ""),
    ("implicit", "People called me a man and it never fit.", X, U, "it never fit", "", "decide whether 'it never fit' rules out manhood"),
    ("implicit", "I've always been a man, even before I had the words for it.", A, U, "I've always been a man", "", ""),
    ("implicit", "I'm not a woman and I'm not a man, I'm something else.", X, X, "I'm not a man", "I'm not a woman", ""),
    ("implicit", "Some days I feel like a man and some days like a woman.", A, A, "like a man", "like a woman", "decide whether 'some days' counts as affirmed"),
    ("implicit", "Honestly, I don't think of myself as having a gender.", X, X, "don't think of myself as having a gender", "don't think of myself as having a gender", ""),
    ("implicit", "I was assigned male at birth, but I'm a woman.", U, A, "", "I'm a woman", "assigned sex alone is not identification"),
    ("implicit", "I was assigned female at birth, and that was never who I was.", U, Q, "", "never who I was", "does this exclude womanhood? decide"),
    ("implicit", "Um, I go by he and him now.", Q, U, "he and him", "", "pronouns only; decide"),
]


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing.
    Purpose:
        Writes every drafted statement to the draft CSV with its relations and a pending review status.
    Errors:
        AssertionError when an evidence phrase is not found inside its statement; it stops the run.
    Variables:
        cols: the CSV column names.
        f: the open output file.
        w: the CSV writer.
        kind: statement type.
        text: the statement.
        mr: manhood relation.
        wr: womanhood relation.
        me: manhood evidence words.
        we: womanhood evidence words.
        note: note for the reviewer.
        ev: one evidence phrase being checked.
    """
    cols = ["text_id", "text", "kind", "manhood_relation", "womanhood_relation", "manhood_evidence",
            "womanhood_evidence", "review_status", "note", "source"]
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for kind, text, mr, wr, me, we, note in ROWS:
            for ev in (me, we):
                assert not ev or ev in text, (text, ev)
            w.writerow([D.text_id(text), text, kind, mr, wr, me, we, "pending", note, "assistant_drafted_transfer"])
    print(f"wrote {OUT.name}: {len(ROWS)} statements")


if __name__ == "__main__":
    main()

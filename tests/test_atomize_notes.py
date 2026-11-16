"""This file checks the note checking rules of scripts/atomize_notes.py for the notes data expansion (silver notes made from interview transcripts).
A note is a short first-person fact taken from a narrator's words in a transcript, and the rules decide which changes to the original words are allowed.
The tests give small examples of allowed and refused notes and check the messages, the exact characters kept from the transcript, and the filler and deletion gates.
The inputs are short made-up quotes, and one test uses a stand-in transcript so no real file is read.
Nothing is written to disk.
Names:
    QUOTE: a sample narrator quote used by the tests.
    CONTEXT: a sample conversation that holds QUOTE between double brackets.
"""

import importlib.util

from averagemeout import collection as C


def script(name):
    """Takes:
        name: the script name without the .py ending, found in the scripts folder.
    Returns:
        The script loaded as a module.
    Purpose:
        Loads a script file so the tests can call its functions.
    Variables:
        spec: the import spec of the script file.
        module: the module object created from that spec.
    """
    spec = importlib.util.spec_from_file_location(name, C.ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


QUOTE = "And I went there for two years, but I did not finish, and then I moved to Brooklyn with my girlfriend."
CONTEXT = "Rodriguez: Where did you study? Smith: I studied at Emerson College in Boston. [[" + QUOTE + "]] It was hard."


def test_a_note_may_only_trim_cut_with_a_mark_and_add_context_from_the_conversation():
    """Checks that a note may only trim, cut with a mark or add short grounded context from the conversation, and that every other change is refused with a clear reason."""
    check = script("atomize_notes").check_note
    assert check(QUOTE, QUOTE, CONTEXT) is None
    assert check("I went there [Emerson College] for two years", QUOTE, CONTEXT) is None  # trimmed, grounded bracket
    assert check('"I moved to Brooklyn with my girlfriend."', QUOTE, CONTEXT) is None  # one fact cut from the end
    assert "negation" in check("I went there [Emerson College] for two years... and then I moved to Brooklyn", QUOTE,
                               CONTEXT)  # the cut drops "but I did not finish"
    assert check("I studied film... at Emerson", "I studied film, um, mostly at night, at Emerson", CONTEXT) is None
    assert "narrator's words" in check("I went there for two years I moved to Brooklyn", QUOTE, CONTEXT)  # unmarked cut
    assert "negation" in check("I went there for two years, but I did... finish", QUOTE, CONTEXT)
    assert "not in the interview" in check("I went there [Harvard] for two years", QUOTE, CONTEXT)
    assert "four words" in check("I went there [Emerson College in Boston, Massachusetts] for two years", QUOTE, CONTEXT)
    assert "identity words" in check("I moved to Brooklyn with my girlfriend [a trans woman]", QUOTE, CONTEXT)
    assert "narrator's words" in check("I attended Emerson for two years", QUOTE, CONTEXT)  # a paraphrase


def test_a_checked_note_keeps_the_transcripts_own_characters():
    """Checks that a checked note keeps the exact characters of the transcript, such as a curly apostrophe."""
    exact = script("atomize_notes").exact
    quote = "I couldn’t really write songs, so I moved to film."
    assert exact("I couldn't really write songs", quote, "film songs") == ("I couldn’t really write songs", None)
    assert exact("so I moved to film [from music]", quote, "music film")[0] == "so I moved to film [from music]"


def test_the_check_refuses_every_way_found_to_change_a_narrators_meaning():
    """Checks that the check refuses cut words, dropped negations, malformed brackets, bare punctuation and brackets that add identity words, while a grounded bracket passes."""
    exact = script("atomize_notes").exact
    assert exact("I am a man", "I am a manager.", "")[0] is None  # a word cut short
    assert exact("I can... sing", "I can't sing", "")[0] is None  # "can't" cut to "can"
    assert exact("I... work", "I cannot work", "")[0] is None  # a dropped negation
    assert exact("[gay... I worked", "I worked", "gay")[0] is None  # a malformed bracket
    assert exact(".", "I worked.", "")[0] is None  # punctuation alone
    hay = "non binary cisgender she Arthur"
    for bracket in ("[non binary]", "[cisgender]", "[she]", "[LA]", "[art]"):
        assert exact(f"I worked {bracket} there", "I worked there", hay)[0] is None, bracket
    assert exact("I worked [with Arthur] there", "I worked there", hay)[0] == "I worked [with Arthur] there"


def test_the_gate_never_finds_a_quote_inside_a_longer_word(monkeypatch):
    """Checks that locating a quote never matches inside a longer word, so the whole-word match is the one found."""
    from averagemeout import transcripts as T
    text = "Smith: I am a manager now, and I am a man."
    monkeypatch.setattr(C, "transcript", lambda n: (text, *T.fold_with_map(text)))
    monkeypatch.setattr(C, "narrator_turns", lambda n: ((7, len(text)),))
    start = C.locate("I am a man", "N", narrator_only=True)[0]
    assert text[start:start + 11] == "I am a man."  # the second, whole-word occurrence


def test_filler_cut_allows_fillers_and_refuses_a_verb_like_or_a_new_word():
    """Checks that the filler gate allows cutting fillers such as um and a filler like, and refuses cutting a verb like or changing a word."""
    import atomize_notes as AT2
    assert AT2.filler_cut("I was, um, really tired", "I was really tired") is None
    assert AT2.filler_cut("I was like really tired", "I was really tired") is None
    assert AT2.filler_cut("I look like a girl", "I look a girl")  # verb "like" stays
    assert AT2.filler_cut("I was tired", "I was exhausted")  # a changed word


def test_silent_cut_allows_deletions_only():
    """Checks that the silent cut gate allows only deletions, and refuses a changed word, a cut negation or a cut bracket."""
    import atomize_notes as AT2
    assert AT2.silent_cut("I'm a brown trans woman.", "I'm brown.") is None
    assert AT2.silent_cut("I'm a brown trans woman.", "I'm black")  # a word changed
    assert AT2.silent_cut("I don't like it", "I like it")  # a negation cut
    assert AT2.silent_cut("[I was] gay and trans", "gay and trans")  # a bracket cut


def test_filler_cut_keeps_a_verb_like_before_a_bare_noun_and_cuts_a_set_off_filler():
    """Checks that a verb like is kept before a bare noun, while a like set off by commas is cut as a filler."""
    import atomize_notes as AT2
    assert AT2.filler_cut("I like cats", "I cats")  # "like" is a verb, whatever follows
    assert AT2.filler_cut("they like dogs", "they dogs")
    assert AT2.filler_cut("I was, like, really tired", "I was, really tired") is None  # set off by commas: a filler
    assert AT2.filler_cut("I, like, think so", "I, think so") is None


def test_deletion_gates_refuse_a_changed_or_added_punctuation_mark():
    """Checks that both deletion gates refuse a changed, removed or added punctuation mark or bracket."""
    import atomize_notes as AT2
    for gate in (AT2.filler_cut, AT2.silent_cut):
        assert gate("I work 9-5.", "I work 9.5.")  # punctuation changed
        assert gate("I work 9-5.", "I work 95.")  # a dash between digits removed
        assert gate("I was um [tired] today", "I was [tired today")  # an unmatched bracket
        assert gate("I was um tired", "I was (tired")  # a bracket added
    assert AT2.filler_cut("I was, um, tired.", "I was tired.") is None
    assert AT2.silent_cut("I'm a brown trans woman.", "I'm brown.") is None


def test_like_stays_after_a_negation_whatever_follows():
    """Checks that the word like is kept as a verb after a negation, whatever follows it."""
    import atomize_notes as AT2
    assert AT2.filler_cut("I don't like when it rains.", "I don't when it rains.")

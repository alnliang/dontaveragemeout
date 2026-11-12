import importlib.util

from averagemeout import collection as C


def script(name):
    spec = importlib.util.spec_from_file_location(name, C.ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


QUOTE = "And I went there for two years, but I did not finish, and then I moved to Brooklyn with my girlfriend."
CONTEXT = "Rodriguez: Where did you study? Smith: I studied at Emerson College in Boston. [[" + QUOTE + "]] It was hard."


def test_a_note_may_only_trim_cut_with_a_mark_and_add_context_from_the_conversation():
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
    exact = script("atomize_notes").exact
    quote = "I couldn’t really write songs, so I moved to film."
    assert exact("I couldn't really write songs", quote, "film songs") == ("I couldn’t really write songs", None)
    assert exact("so I moved to film [from music]", quote, "music film")[0] == "so I moved to film [from music]"

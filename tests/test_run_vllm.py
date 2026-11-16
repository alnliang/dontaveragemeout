"""Checks the vLLM run script for the notes data expansion (silver notes from transcripts).

This file checks that the script saves model answers in chunks and gives long prompts only the room that is left.
It replaces the vLLM engine and tokenizer with small fakes and sets up a temporary responses folder, so no GPU or
model is needed. The output is a temporary answers file that the test reads back.
"""
import importlib.util
import json
import sys
import types
from types import SimpleNamespace

from averagemeout import collection as C
from averagemeout import llm


def script(name):
    """Takes:
        name: file stem of a script inside the repository scripts folder.
    Returns:
        The loaded module object for that script.
    Purpose:
        Loads a script by path so its functions can be called in tests.
    Variables:
        spec: import spec built from the script path.
        module: the new module made from the spec and executed.
    """
    spec = importlib.util.spec_from_file_location(name, C.ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_vllm_answers_are_saved_per_chunk_and_long_prompts_get_the_room_left(tmp_path, monkeypatch):
    """Checks that answers are saved chunk by chunk, that a prompt with no room left is skipped, and that other prompts get the remaining token room."""
    calls = []

    class Tokenizer:
        """Fake tokenizer that reports a fixed prompt length."""

        def apply_chat_template(self, chat, **kwargs):
            """Takes:
                chat: list of chat messages, where the second holds the prompt.
                kwargs: ignored template options.
            Returns:
                A list of zeros, 48,000 long for the Dean Spade prompt and 40,000 long otherwise.
            Purpose:
                Fakes token counting so one prompt is too long for the context.
            """
            return [0] * (48_000 if "Dean Spade" in chat[1]["content"][:2000] else 40_000)

    class Engine:
        """Fake vLLM engine that returns an empty details answer for every chat."""

        def __init__(self, **kwargs):
            """Takes:
                kwargs: ignored engine options.
            Returns:
                Nothing.
            Purpose:
                Accepts the real engine options and does nothing.
            """
            pass

        def get_tokenizer(self):
            """Takes:
                Nothing.
            Returns:
                The fake Tokenizer.
            Purpose:
                Gives the script the fake tokenizer.
            """
            return Tokenizer()

        def chat(self, chats, params, chat_template_kwargs=None):
            """Takes:
                chats: list of chats to answer.
                params: one sampling settings object per chat.
                chat_template_kwargs: ignored template options.
            Returns:
                A list with one fake result per chat, each holding the text of an empty details answer.
            Purpose:
                Fakes generation and records each chat's max_tokens in calls.
            Variables:
                p: one sampling settings object.
            """
            calls.append([p.max_tokens for p in params])
            return [SimpleNamespace(prompt_token_ids=[0], outputs=[SimpleNamespace(
                finish_reason="stop", text='{"details": []}', token_ids=[0])]) for _ in chats]

    vllm = types.ModuleType("vllm")
    vllm.LLM, vllm.SamplingParams = Engine, lambda **kw: SimpleNamespace(**kw)
    sampling = types.ModuleType("vllm.sampling_params")
    sampling.StructuredOutputsParams = lambda **kw: kw
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", sampling)
    monkeypatch.setattr(llm, "RESPONSES", tmp_path)
    monkeypatch.setattr(C, "transcript", lambda n: (f"{n} transcript", "", []))
    monkeypatch.setattr(C, "cluster_block", lambda clusters, narrator: ", ".join(clusters))
    monkeypatch.setattr("sys.argv", ["run_vllm.py", "--pipeline", "P1", "--model", "gemma4", "--narrators", "Aoife",
                                     "Dean Spade", "Dezi", "--chunk", "1"])
    script("run_vllm").main()
    assert calls == [[9136] * 5, [9136] * 5]  # Dean Spade (1,136 tokens of room) skipped; 49,152 - 40,000 - 16 left
    rows = [json.loads(line) for line in open(tmp_path / "gemma4.jsonl")]
    assert len(rows) == 10 and all(r["parsed"] == {"details": []} for r in rows)

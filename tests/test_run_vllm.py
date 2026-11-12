import importlib.util
import json
import sys
import types
from types import SimpleNamespace

from averagemeout import collection as C
from averagemeout import llm


def script(name):
    spec = importlib.util.spec_from_file_location(name, C.ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_vllm_answers_are_saved_per_chunk_and_long_prompts_get_the_room_left(tmp_path, monkeypatch):
    calls = []

    class Tokenizer:
        def apply_chat_template(self, chat, **kwargs):
            return [0] * (48_000 if "Dean Spade" in chat[1]["content"][:2000] else 40_000)

    class Engine:
        def __init__(self, **kwargs):
            pass

        def get_tokenizer(self):
            return Tokenizer()

        def chat(self, chats, params, chat_template_kwargs=None):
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

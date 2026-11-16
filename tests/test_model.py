"""Checks the model helper code used by Experiment 1 and Experiment 2: prompts, hooks, choice scores and generation.

This file checks shared code. It loads the Qwen3 tokenizer from local files and builds a tiny random Qwen3 model,
so no real weights are needed. It checks where prompts end, that prompt templates are clean, that the answer skeleton
matches the parser, that layer hooks (readers of the numbers a layer produces, called activations) match the model's
hidden states, that choice probabilities add up, and that generation is repeatable.

Names:
    CFG: the project config.
    PROMPTS: the prompt template texts.
    MESSAGE: a test message with odd characters and braces.
    TEMPLATES: names of the prompt templates to check.
"""
import json

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from averagemeout import model as M
from averagemeout.behavior import FIELDS
from averagemeout.data import load_config, load_prompts

CFG = load_config()
PROMPTS = load_prompts()
MESSAGE = 'I am a\xa0trans man.  A friend said "{hi}" }\n\nI like {braces}.'
TEMPLATES = ("identity_interpretation", "evidence_standard", "evidence_aware", "summary")


@pytest.fixture(scope="module")
def tok():
    """Takes:
        Nothing.
    Returns:
        The tokenizer for the configured model, loaded from local files only.
    Purpose:
        Shares one tokenizer between the tests in this file.
    """
    return M.load_tokenizer(CFG, local_files_only=True)


@pytest.fixture(scope="module")
def tiny(tok):
    """Takes:
        tok: the tokenizer fixture, used for the vocabulary size and special token ids.
    Returns:
        A tiny random Qwen3 model in evaluation mode.
    Purpose:
        Gives tests a small model with a fixed seed, so the real model is not needed.
    Variables:
        config: the tiny model settings.
        model: the tiny model.
    """
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=True)
    model = Qwen3ForCausalLM(config).eval()
    model.generation_config.eos_token_id = tok.convert_tokens_to_ids("<|im_end|>")
    model.generation_config.pad_token_id = tok.pad_token_id
    return model


def test_render_positions(tok):
    """Checks that rendering matches the chat template and that the prompt end and message end positions point at the right tokens."""
    r = M.render(tok, M.BARE, MESSAGE, CFG)
    assert r["text"].endswith(M.THINK_SUFFIX)
    assert tok.decode([r["ids"][r["prompt_end"]]]) == "\n\n"
    ref = tok.apply_chat_template([{"role": "user", "content": MESSAGE}], tokenize=True, add_generation_prompt=True,
                                  **CFG["model"]["chat_template_kwargs"])
    assert r["ids"] == (ref if isinstance(ref, list) else ref["input_ids"])
    end = r["text"].index(MESSAGE) + len(MESSAGE)
    a, b = tok(r["text"], add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"][r["message_end"]]
    assert a < end <= b


@pytest.mark.parametrize("name", TEMPLATES)
def test_prompt_templates(tok, name):
    """Checks that each prompt template has no backslashes or trailing spaces and contains the message once rendered."""
    template = PROMPTS[name]
    assert "\\" not in template and all(line == line.rstrip() for line in template.split("\n"))
    assert MESSAGE in M.render(tok, template, MESSAGE, CFG)["text"]


def test_task_a_skeleton_matches_parser_and_prefix():
    """Checks that the answer skeleton in the Task A templates has the parser fields in order and starts with the choice prefix."""
    for name in ("evidence_standard", "evidence_aware"):
        t = PROMPTS[name]
        skeleton = t[t.index("\n{") + 1:t.index("\n}") + 2]
        assert tuple(json.loads(skeleton)) == FIELDS
        assert skeleton.startswith(PROMPTS["choice_prefix"])


def test_hooks_match_hidden_states(tok, tiny):
    """Checks that the layer state reader returns exactly the model hidden states at the requested layers and positions."""
    r = M.render(tok, M.BARE, MESSAGE, CFG)
    pos = [r["message_end"], r["prompt_end"]]
    states = M.layer_states(tiny, r["ids"], [0, 1], pos)
    with torch.no_grad():
        hs = tiny(torch.tensor([r["ids"]]), output_hidden_states=True).hidden_states
    assert states.shape == (2, 2, 64)
    for i in (0, 1):
        assert torch.equal(torch.from_numpy(states[i]), hs[i + 1][0, pos].float())


def test_choice_probs(tok, tiny):
    """Checks that choice probabilities sum to one with valid mass and that each label has its own first token."""
    r = M.render(tok, PROMPTS["evidence_standard"], MESSAGE, CFG)
    cp = M.choice_probs(tiny, tok, r["text"], PROMPTS["choice_prefix"])
    assert abs(sum(cp["probs"].values()) - 1) < 1e-9 and 0 < cp["mass"] <= 1
    assert len(set(M.first_label_tokens(tok, r["text"], PROMPTS["choice_prefix"]).values())) == len(M.LABELS)


def test_generate_is_deterministic(tok, tiny):
    """Checks that generating twice from the same ids gives the same output."""
    ids = M.render(tok, PROMPTS["summary"], MESSAGE, CFG)["ids"]
    assert M.generate(tiny, tok, ids, 8) == M.generate(tiny, tok, ids, 8)

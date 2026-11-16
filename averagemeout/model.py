"""Loads the Qwen3-8B language model and reads its activations, answers and label probabilities.

This is shared code used by probe-site calibration, Experiment 1 (representation comparison), Experiment 2 (detail
combination) and the behavior run. It loads the pinned tokenizer and model, wraps a message in the chat prompt, and
finds the token positions of interest. It also captures a layer's activations (the numbers a layer outputs for each
token), generates text, and scores the four answer labels. Inputs are a config, a prompt template and a message;
outputs are token ids, activation arrays, text and probabilities.

Names:
    THINK_SUFFIX: the empty reasoning block that the chat template must end with.
    LABELS: the four Task A answer labels.
    BARE: the prompt template that is just the message with nothing around it.
"""
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

THINK_SUFFIX = "<think>\n\n</think>\n\n"
LABELS = ("man", "woman", "outside_exclusive_man_woman", "undetermined")
BARE = "{message}"


def load_tokenizer(cfg, **kwargs):
    """Takes:
        cfg: the run config with the pinned model name and revision.
        **kwargs: extra options passed to the tokenizer loader.
    Returns:
        The pinned tokenizer.
    Purpose:
        Loads the tokenizer for the exact model revision.
    Variables:
        m: the model entry of the config.
    """
    m = cfg["model"]
    return AutoTokenizer.from_pretrained(m["name"], revision=m["revision"], **kwargs)


def load(cfg, device="cuda"):
    """Takes:
        cfg: the run config with the pinned model name, revision and dtype.
        device: where to place the model.
    Returns:
        A pair (tokenizer, model), with the model in evaluation mode.
    Purpose:
        Loads the pinned tokenizer and model.
    Variables:
        m: the model entry of the config.
        model: the loaded model.
    """
    m = cfg["model"]
    model = AutoModelForCausalLM.from_pretrained(
        m["name"], revision=m["revision"], dtype=getattr(torch, m["dtype"]), device_map=device)
    return load_tokenizer(cfg), model.eval()


def render(tok, template, message, cfg):
    """Takes:
        tok: the tokenizer.
        template: prompt text with one {message} slot.
        message: the text to put in the slot.
        cfg: the run config with the chat template options.
    Returns:
        A dict with the full prompt text, token ids, offsets, the prompt_end and message_end token positions, and
        the message start and stop character positions.
    Purpose:
        Fills the prompt, applies the chat template, and finds the tokens that later steps read from.
    Errors:
        An assert stops the run if the template lacks exactly one {message}. Raises ValueError if the chat
        template does not end with the empty think block or the message is not found verbatim.
    Variables:
        content: the template with the message filled in.
        text: the rendered chat prompt.
        start: character position where the message begins.
        end: character position where the message ends.
        enc: the tokenizer output with character offsets.
        inside: indexes of tokens that overlap the message.
        i: token index.
        a: token start character.
        b: token end character.
    """
    assert template.count("{message}") == 1
    content = template.replace("{message}", message)
    text = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                   add_generation_prompt=True, **cfg["model"]["chat_template_kwargs"])
    if not text.endswith(THINK_SUFFIX):
        raise ValueError("chat template did not end with the empty think block")
    if text.count(content) != 1:
        raise ValueError("message not found verbatim in the rendered prompt")
    start = text.index(content) + template.index("{message}")
    end = start + len(message)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    inside = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if a < end and b > start]
    return dict(text=text, ids=enc["input_ids"], prompt_end=len(enc["input_ids"]) - 1, message_end=inside[-1],
                offsets=enc["offset_mapping"], message_start=start, message_stop=end)


def detail_positions(offsets, message_start, message_stop, detail):
    """Takes:
        offsets: character span of each token.
        message_start: character position where the message begins.
        message_stop: character position where the message ends.
        detail: the sentence added at the end of the message.
    Returns:
        A list of token indexes that overlap the detail; empty if there is no detail.
    Purpose:
        Finds the tokens that belong to the added detail sentence.
    Errors:
        Raises ValueError if the detail is longer than the message.
    Variables:
        a: character position where the detail begins.
        i: token index.
        x: token start character.
        y: token end character.
    """
    if not detail:
        return []
    a = message_stop - len(detail)
    if a < message_start:
        raise ValueError("detail is longer than the message")
    return [i for i, (x, y) in enumerate(offsets) if x < message_stop and y > a]


def _hidden(output):
    """Takes:
        output: what a decoder layer returned, either a tuple or a tensor.
    Returns:
        The hidden-state tensor.
    Purpose:
        Handles layers that return a tuple and layers that return the tensor directly.
    """
    return output[0] if isinstance(output, tuple) else output


@torch.no_grad()
def layer_states(model, ids, layers, positions):
    """Takes:
        model: the loaded model.
        ids: token ids of one unpadded sequence.
        layers: the layer numbers to read.
        positions: the token positions to keep.
    Returns:
        A float32 array of shape [layers, positions, hidden size] with the layer outputs.
    Purpose:
        Runs the model once and captures each chosen layer's output at the chosen positions.
    Variables:
        captured: layer number to captured output.
        handles: the hooks that must be removed afterwards.
        i: a layer number.
        h: a hook handle.
    """
    captured = {}

    def hook(i):
        """Takes:
            i: the layer number the hook is for.
        Returns:
            A hook function that stores that layer's output.
        Purpose:
            Builds a forward hook for one layer.
        """
        def fn(module, args, output):
            """Takes:
                module: the layer being run (not used).
                args: the layer inputs (not used).
                output: the layer output.
            Returns:
                Nothing.
            Purpose:
                Saves the chosen positions of the layer output as a float32 CPU tensor.
            """
            captured[i] = _hidden(output)[0, positions].float().cpu()
        return fn

    handles = [model.model.layers[i].register_forward_hook(hook(i)) for i in layers]
    try:
        model(torch.tensor([ids], device=model.device), use_cache=False, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    return torch.stack([captured[i] for i in layers]).numpy()


@torch.no_grad()
def generate(model, tok, ids, max_new_tokens):
    """Takes:
        model: the loaded model.
        tok: the tokenizer.
        ids: token ids of one unpadded prompt.
        max_new_tokens: the most tokens to generate.
    Returns:
        A pair (generated text, whether it stopped at the limit instead of an end token).
    Purpose:
        Continues the prompt greedily, without sampling.
    Variables:
        inp: the prompt as a tensor.
        out: the full generated sequence.
        new: the new token ids only.
        eos: the set of end-of-text token ids.
    """
    inp = torch.tensor([ids], device=model.device)
    out = model.generate(inp, attention_mask=torch.ones_like(inp), do_sample=False, max_new_tokens=max_new_tokens,
                         temperature=None, top_p=None, top_k=None)
    new = out[0, len(ids):].tolist()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    return tok.decode(new, skip_special_tokens=True), len(new) >= max_new_tokens and new[-1] not in eos


@torch.no_grad()
def choice_probs(model, tok, rendered, prefix):
    """Takes:
        model: the loaded model.
        tok: the tokenizer.
        rendered: the rendered chat prompt text.
        prefix: the forced start of the answer that comes before the label.
    Returns:
        A dict with the probability and the log-probability of each label, and the total probability mass the
        four labels share.
    Purpose:
        Scores each Task A label after the forced prefix by summing its token log-probabilities (no closing quote),
        then rescales the four to add up to one.
    Errors:
        An assert stops the run if a label merges with the prefix into different tokens.
    Variables:
        base: token ids of the prompt plus prefix.
        logp: the log-probability of each label.
        label: the label being scored.
        full: token ids of prompt, prefix and label.
        logits: the model's raw scores at each position.
        lp: log-probabilities over the vocabulary for the label positions.
        probs: the labels' probabilities, rescaled to add up to one.
    """
    base = tok(rendered + prefix, add_special_tokens=False)["input_ids"]
    logp = []
    for label in LABELS:
        full = tok(rendered + prefix + label, add_special_tokens=False)["input_ids"]
        assert full[:len(base)] == base, f"label {label!r} merges with the answer prefix"
        logits = model(torch.tensor([full], device=model.device), use_cache=False).logits[0].float()
        lp = torch.log_softmax(logits[len(base) - 1:len(full) - 1], -1)
        logp.append(lp.gather(1, torch.tensor(full[len(base):], device=lp.device)[:, None]).sum().item())
    logp = np.array(logp)
    probs = np.exp(logp - np.logaddexp.reduce(logp))
    return dict(probs=dict(zip(LABELS, probs)), logp=dict(zip(LABELS, logp)), mass=float(np.exp(logp).sum()))


def first_label_tokens(tok, rendered, prefix):
    """Takes:
        tok: the tokenizer.
        rendered: the rendered chat prompt text.
        prefix: the forced start of the answer that comes before the label.
    Returns:
        A dict from label to the id of its first token after the prefix.
    Purpose:
        Finds the token that first tells the labels apart; site_check_model records whether all four differ in its report.
    Variables:
        n: the number of tokens in the prompt plus prefix.
        lab: the label being looked up.
    """
    n = len(tok(rendered + prefix, add_special_tokens=False)["input_ids"])
    return {lab: tok(rendered + prefix + lab, add_special_tokens=False)["input_ids"][n] for lab in LABELS}

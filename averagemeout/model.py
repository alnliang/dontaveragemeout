import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

THINK_SUFFIX = "<think>\n\n</think>\n\n"
LABELS = ("man", "woman", "outside_exclusive_man_woman", "undetermined")
BARE = "{message}"


def load_tokenizer(cfg, **kwargs):
    m = cfg["model"]
    return AutoTokenizer.from_pretrained(m["name"], revision=m["revision"], **kwargs)


def load(cfg, device="cuda"):
    """Pinned tokenizer and model in eval mode."""
    m = cfg["model"]
    model = AutoModelForCausalLM.from_pretrained(
        m["name"], revision=m["revision"], dtype=getattr(torch, m["dtype"]), device_map=device)
    return load_tokenizer(cfg), model.eval()


def render(tok, template, message, cfg):
    """Fill a prompt, apply the chat template, and locate the prompt_end and message_end tokens."""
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
    """Token indices overlapping the last len(detail) characters of the message (the added sentence)."""
    if not detail:
        return []
    a = message_stop - len(detail)
    if a < message_start:
        raise ValueError("detail is longer than the message")
    return [i for i, (x, y) in enumerate(offsets) if x < message_stop and y > a]


def _hidden(output):
    return output[0] if isinstance(output, tuple) else output


@torch.no_grad()
def layer_states(model, ids, layers, positions):
    """Decoder-layer outputs at the given positions for one unpadded sequence, as float32 [L, P, d]."""
    captured = {}

    def hook(i):
        def fn(module, args, output):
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
    """Greedy continuation of one unpadded prompt; returns (text, hit_limit)."""
    inp = torch.tensor([ids], device=model.device)
    out = model.generate(inp, attention_mask=torch.ones_like(inp), do_sample=False, max_new_tokens=max_new_tokens,
                         temperature=None, top_p=None, top_k=None)
    new = out[0, len(ids):].tolist()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    return tok.decode(new, skip_special_tokens=True), len(new) >= max_new_tokens and new[-1] not in eos


@torch.no_grad()
def choice_probs(model, tok, rendered, prefix):
    """Task A label probabilities after a forced answer prefix, from summed label-token log-probs (no closing quote)."""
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
    """First token id of each label after the prefix (site_check_model asserts they differ)."""
    n = len(tok(rendered + prefix, add_special_tokens=False)["input_ids"])
    return {lab: tok(rendered + prefix + lab, add_special_tokens=False)["input_ids"][n] for lab in LABELS}

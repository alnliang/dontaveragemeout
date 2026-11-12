"""P4's classifier: a small encoder fine-tuned to tell which transcript sentences the team picked a detail from.

Leave-one-narrator-out: the model scoring a narrator never trains on that narrator's sentences.
"""
import numpy as np
import pandas as pd
import torch

from averagemeout import collection as C
from averagemeout import retrieval as R

MODEL = ("answerdotai/ModernBERT-base", "8949b909ec900327062f0ebf497f51aef5e6f0c8")


def examples(narrator):
    """One row per sentence: the sentence, its neighbours in the same turn, and whether it holds a linked note."""
    s = R.sentences(narrator).reset_index(drop=True)
    text = C.transcript(narrator)[0]
    g = C.gold()
    g = g[(g["narrator"] == narrator) & g["status"].isin(R.REVIEWED_OR_AGREED)]
    spans = list(zip(g["start"], g["end"]))
    sents = [text[a:e] for a, e in zip(s["start"], s["end"])]
    turn = (s["start"] - s["end"].shift(fill_value=0) > 2).cumsum()  # a gap of more than 2 characters starts a turn
    prev = [sents[i - 1] if i and turn[i] == turn[i - 1] else "" for i in range(len(s))]
    nxt = [sents[i + 1] if i + 1 < len(s) and turn[i] == turn[i + 1] else "" for i in range(len(s))]
    return s.assign(text=sents, context=[f"{p} … {n}".strip(" …") for p, n in zip(prev, nxt)],
                    label=[int(any(C.same_span((a, e), sp) for sp in spans)) for a, e in zip(s["start"], s["end"])])


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def train_and_score(held_out, narrators, **settings):
    """Fine-tune on every narrator but `held_out`, then return its sentences with the predicted probability."""
    return score(fit([n for n in narrators if n != held_out], **settings), held_out)


def fit(narrators, epochs=2, lr=3e-5, batch=16, max_len=192, seed=618):
    """Fine-tune on `narrators`' sentences; returns what score() needs."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(MODEL[0], revision=MODEL[1])
    model = AutoModelForSequenceClassification.from_pretrained(MODEL[0], revision=MODEL[1], num_labels=2).to(device())
    train = pd.concat([examples(n) for n in narrators], ignore_index=True)
    pos = train["label"].mean()
    weight = torch.tensor([1.0, float((1 - pos) / pos)], device=device())  # balanced, like the logistic regression
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * int(np.ceil(len(train) / batch))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / (0.1 * steps)) * max(0.0, 1 - k / steps))
    rng = np.random.default_rng(seed)

    def encode(df):
        enc = tok(df["text"].tolist(), df["context"].tolist(), truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt")
        return {k: v.to(device()) for k, v in enc.items()}

    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(train))
        for i in range(0, len(order), batch):
            part = train.iloc[order[i:i + batch]]
            logits = model(**encode(part)).logits
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor(part["label"].values, device=device()),
                                                     weight=weight)
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
    model.eval()
    return model, encode


def score(trained, narrator):
    """A narrator's sentences (start, end, label) with the trained selector's probability that each holds a note."""
    model, encode = trained
    test = examples(narrator)
    probs = []
    with torch.no_grad():
        for i in range(0, len(test), 64):
            probs += torch.softmax(model(**encode(test.iloc[i:i + 64])).logits.float(), -1)[:, 1].tolist()
    return test[["start", "end", "label"]].assign(prob=probs)

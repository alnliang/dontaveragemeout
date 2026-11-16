"""Further trains a small pretrained text model (an encoder, which turns a sentence into numbers) to guess which interview sentences the team picked a detail from.

This belongs to the notes data expansion (silver notes from transcripts), in the pipeline called P4. It trains on the
hand-picked links between notes and transcript sentences, and scores each sentence with the chance that it holds a note.
It is leave-one-narrator-out: the model that scores a narrator never trains on that narrator's sentences.
Input is the gold notes and the transcripts; output is a table of sentence spans with probabilities.

Names:
    MODEL: the pinned encoder, as (Hugging Face name, exact revision).
"""
import numpy as np
import pandas as pd
import torch

from averagemeout import collection as C
from averagemeout import retrieval as R

MODEL = ("answerdotai/ModernBERT-base", "8949b909ec900327062f0ebf497f51aef5e6f0c8")


def examples(narrator):
    """Takes:
        narrator: the narrator whose transcript is split into sentences.
    Returns:
        A table with one row per sentence: its span, its text, the neighbouring sentences in the same turn as
        context, and a 0/1 label for whether a reviewed note links to it.
    Purpose:
        Builds the training and scoring examples for one narrator.
    Variables:
        s: the sentence spans of the narrator.
        text: the full transcript text.
        g: the reviewed gold notes of this narrator.
        spans: the (start, end) of each linked note span.
        sents: the sentence texts.
        turn: a turn number for each sentence.
        prev: the sentence before each one in its turn, or empty.
        nxt: the sentence after each one in its turn, or empty.
        a: start offset of a span.
        e: end offset of a span.
        i: sentence position.
        p: previous sentence text.
        n: next sentence text.
        sp: a linked note span.
    """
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
    """Takes:
        Nothing.
    Returns:
        The device name: "cuda", "mps" or "cpu", whichever is available first.
    Purpose:
        Chooses where the encoder runs.
    """
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def train_and_score(held_out, narrators, **settings):
    """Takes:
        held_out: the narrator to score; never used for training.
        narrators: all narrators available.
        **settings: training options passed on to fit().
    Returns:
        A table of the held-out narrator's sentences with a predicted probability.
    Purpose:
        Runs one leave-one-narrator-out round: trains on the others, then scores the held-out one.
    Variables:
        n: a narrator name.
    """
    return score(fit([n for n in narrators if n != held_out], **settings), held_out)


def fit(narrators, epochs=2, lr=3e-5, batch=16, max_len=192, seed=618):
    """Takes:
        narrators: the narrators whose sentences are used for training.
        epochs: passes over the training data.
        lr: peak learning rate.
        batch: sentences per training step.
        max_len: longest input in tokens; longer input is cut.
        seed: random seed for training and shuffling.
    Returns:
        A pair (trained model, encode function) that score() needs.
    Purpose:
        Fine-tunes the encoder to tell sentences that hold a note from those that do not, weighting the classes evenly.
    Variables:
        tok: the tokenizer.
        model: the classifier being trained.
        train: all training examples joined together.
        pos: share of positive examples.
        weight: class weights that balance the loss.
        opt: the optimizer.
        steps: total number of training steps.
        sched: the learning-rate schedule (warm-up, then linear decay).
        k: the current step number.
        rng: random generator for shuffling.
        order: shuffled row order for one epoch.
        i: start position of the current batch.
        part: the rows of the current batch.
        logits: the model's raw outputs for the batch.
        loss: the weighted cross-entropy loss.
        n: a narrator name.
        v: a tensor inside encode().
    """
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
        """Takes:
            df: a table with text and context columns.
        Returns:
            A dict of input tensors on the chosen device.
        Purpose:
            Turns sentences and their context into model inputs.
        Variables:
            enc: the tokenizer output.
            k: an input name.
            v: the tensor stored under that name.
        """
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
    """Takes:
        trained: the pair returned by fit().
        narrator: the narrator to score.
    Returns:
        A table with start, end, label and prob (the chance the sentence holds a note).
    Purpose:
        Scores every sentence of one narrator with the trained selector.
    Variables:
        model: the trained classifier.
        encode: the input-building function from fit().
        test: the narrator's examples.
        probs: the probabilities collected so far.
        i: start position of the current batch.
    """
    model, encode = trained
    test = examples(narrator)
    probs = []
    with torch.no_grad():
        for i in range(0, len(test), 64):
            probs += torch.softmax(model(**encode(test.iloc[i:i + 64])).logits.float(), -1)[:, 1].tolist()
    return test[["start", "end", "label"]].assign(prob=probs)

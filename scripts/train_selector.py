"""Fine-tune P4's sentence selector leave-one-narrator-out, for the notes data expansion.

Each held-out narrator's sentence probabilities (start, end, label, prob) are saved to outputs/collection/selector/<narrator>.csv, which run_collection.py --pipeline P4 (the pipeline that sends only the selector's top sentences to the language model) reads. A narrator outside the gold data (--narrators candidates) is scored by one model trained on all 17 gold narrators. The selector is a small language model that scores how likely a sentence is to hold a note.
"""
import argparse

from averagemeout import collection as C
from averagemeout import selector as S
from averagemeout import transcripts as T
from averagemeout.data import OUTPUTS


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing.
    Purpose:
        Trains and scores the selector for each requested narrator and writes one CSV per narrator.
    Variables:
        ap: the argument parser.
        args: the parsed arguments.
        out: output folder.
        everyone: names of the gold narrators.
        shared: model trained on all gold narrators, made on first need.
        n: one narrator name.
        df: sentence scores of that narrator.
        top: the highest-scoring sentences.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--narrators", nargs="+", default=["dev"], help="dev, test, or narrator names")
    args = ap.parse_args()
    out = OUTPUTS / "collection" / "selector"
    out.mkdir(parents=True, exist_ok=True)
    everyone = sorted(C.gold()["narrator"].unique())
    shared = None  # narrators outside the gold data (the expansion) share one model trained on every gold narrator
    for n in C.narrators(args.narrators):
        if n not in everyone:
            shared = shared or S.fit(everyone)
            df = S.score(shared, n)
            df.to_csv(out / f"{T.slug(n)}.csv", index=False)
            print(f"{n}: {len(df)} sentences scored by the model trained on all gold narrators", flush=True)
            continue
        df = S.train_and_score(n, everyone)
        df.to_csv(out / f"{T.slug(n)}.csv", index=False)
        top = df.nlargest(max(1, int(df["label"].sum())), "prob")
        print(f"{n}: {len(df)} sentences, {int(df['label'].sum())} hold notes; "
              f"precision of the top {len(top)}: {top['label'].mean():.2f}", flush=True)


if __name__ == "__main__":
    main()

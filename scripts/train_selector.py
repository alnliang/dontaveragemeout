"""Fine-tune P4's sentence selector leave-one-narrator-out and save each held-out narrator's sentence probabilities to
outputs/collection/selector/<narrator>.csv (start, end, label, prob). run_collection.py picks --pipeline P4 reads them."""
import argparse

from averagemeout import collection as C
from averagemeout import selector as S
from averagemeout import transcripts as T
from averagemeout.data import OUTPUTS


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--narrators", nargs="+", default=["dev"], help="dev, test, or narrator names")
    args = ap.parse_args()
    out = OUTPUTS / "collection" / "selector"
    out.mkdir(parents=True, exist_ok=True)
    everyone = sorted(C.gold()["narrator"].unique())
    for n in C.narrators(args.narrators):
        df = S.train_and_score(n, everyone)
        df.to_csv(out / f"{T.slug(n)}.csv", index=False)
        top = df.nlargest(max(1, int(df["label"].sum())), "prob")
        print(f"{n}: {len(df)} sentences, {int(df['label'].sum())} hold notes; "
              f"precision of the top {len(top)}: {top['label'].mean():.2f}", flush=True)


if __name__ == "__main__":
    main()

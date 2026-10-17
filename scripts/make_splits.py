"""Write data/splits/speakers.csv: round(n/3) speakers per group held out, seeded."""
import argparse

import numpy as np
import pandas as pd

from averagemeout.data import SPLITS, load_config, load_pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    cfg = load_config(ap.parse_args().config)
    scopes = load_pairs().groupby("speaker_name")["comparison_scope"].unique()
    assert all(len(s) == 1 for s in scopes) and set(cfg["speakers"]) == set(scopes.index)
    rng = np.random.default_rng(cfg["splits"]["seed"])
    rows = []
    for group in sorted({v["group"] for v in cfg["speakers"].values()}):
        names = sorted(n for n, v in cfg["speakers"].items() if v["group"] == group)
        held = set(rng.choice(names, size=round(len(names) / 3), replace=False))
        rows += [dict(speaker_name=n, comparison_scope=scopes[n][0], group=group,
                      split="heldout" if n in held else "dev") for n in names]
    out = pd.DataFrame(rows).to_csv(index=False, lineterminator="\n")
    if SPLITS.exists() and SPLITS.read_text(encoding="utf-8") != out:
        raise SystemExit(f"{SPLITS} exists with different content; refusing to overwrite the held-out split")
    SPLITS.parent.mkdir(parents=True, exist_ok=True)
    SPLITS.write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()

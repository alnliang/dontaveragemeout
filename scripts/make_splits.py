"""Write data/splits/speakers.csv: round(n/3) speakers per group held out, seeded.

This is shared setup for Experiments 1 and 2. It reads the speaker groups and the seed from the config (configs/default.yaml by default) and the pairs file for each speaker's comparison scope. It splits each group into dev and heldout speakers. It refuses to overwrite an existing split file whose content would change, so the held-out split stays fixed.
"""
import argparse

import numpy as np
import pandas as pd

from averagemeout.data import SPLITS, load_config, load_pairs


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing.
    Purpose:
        Chooses the held-out speakers of each group with a fixed seed and writes the split file.
    Errors:
        AssertionError when a speaker has several scopes or the config and pairs lists differ. SystemExit when the file exists with different content; nothing is overwritten.
    Variables:
        ap: the argument parser.
        cfg: the config.
        scopes: comparison scope per speaker.
        rng: random generator.
        rows: output rows.
        group: one group name.
        names: speakers of the group.
        held: speakers held out.
        v: one speaker's config entry.
        n: one speaker name.
        s: the comparison scopes of one speaker.
        out: the CSV text.
    """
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

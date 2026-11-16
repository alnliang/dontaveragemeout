"""Save the model's activations for every calibration text at every layer, at prompt_end and at message_end.

This belongs to probe-site calibration (the site_ files): it makes the data that scripts/site_train_probes.py uses to pick the layer.
An activation is the vector of numbers the model holds at one layer for one text position; prompt_end is the last prompt position and message_end is the end of the message, kept as a diagnostic.
Input is the config and the calibration statements built from it (the draft only for smoke runs).
Output is prompt_end.npy and message_end.npy, an index.csv with token counts and an environment note, in outputs/activations/calibration (or calibration_draft).
"""
import argparse

import numpy as np

from averagemeout import model as M
from averagemeout.data import OUTPUTS, build_calibration, load_config, write_env


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing.
    Purpose:
        Run the model on each calibration text and write the activations of all layers to disk arrays, with an index of the texts.
    Variables:
        ap: the argument parser.
        args: the parsed command-line options.
        cfg: the loaded config.
        cal: the calibration table.
        tok: the tokenizer.
        model: the language model.
        n_layers: the number of model layers.
        d: the hidden size of the model.
        out: the output folder.
        arrays: one disk array per position, shaped texts by layers by hidden size.
        pos: a position name, prompt_end or message_end.
        n_tokens: token count of each text.
        i: the row number of a text.
        text: one calibration text.
        r: the rendered text.
        states: layer states at the two positions.
        a: one disk array.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--draft", action="store_true", help="use the unapproved draft (smoke runs only)")
    ap.add_argument("--limit", type=int, help="keep the first N texts per class (smoke runs only)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cal = build_calibration(cfg, allow_draft=args.draft)
    if args.limit:
        cal = cal.groupby("class", sort=False).head(args.limit)
    tok, model = M.load(cfg)
    n_layers, d = len(model.model.layers), model.config.hidden_size
    out = OUTPUTS / "activations" / ("calibration_draft" if args.draft or args.limit else "calibration")
    out.mkdir(parents=True, exist_ok=True)
    arrays = {pos: np.lib.format.open_memmap(out / f"{pos}.npy", mode="w+", dtype=np.float32, shape=(len(cal), n_layers, d))
              for pos in ("prompt_end", "message_end")}
    n_tokens = []
    for i, text in enumerate(cal["text"]):
        r = M.render(tok, M.BARE, text, cfg)
        states = M.layer_states(model, r["ids"], range(n_layers), [r["prompt_end"], r["message_end"]])
        arrays["prompt_end"][i], arrays["message_end"][i] = states[:, 0], states[:, 1]
        n_tokens.append(len(r["ids"]))
    for a in arrays.values():
        a.flush()
    cal.assign(n_tokens=n_tokens).to_csv(out / "index.csv", index=False)
    write_env(out, cfg)
    print(f"wrote {len(cal)} texts x {n_layers} layers to {out}")


if __name__ == "__main__":
    main()

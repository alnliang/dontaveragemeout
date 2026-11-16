"""Save the model's internal activations for the axis-calibration statements at the frozen probe site.

This is a step of Experiment 1 (representation comparison: manhood and womanhood measurements fitted on calibration statements).
An activation is the vector of numbers a model layer holds for a text; a probe is a simple linear readout trained on such vectors.
It reads the axis-calibration CSV and the frozen site and probe files in outputs/probes, runs Qwen3-8B on each statement,
and writes an activation cache to outputs/activations/axis_calibration. The labels are never part of the model input.
The --draft flag allows extraction from pending (not yet reviewed) statements; fitting later always needs a reviewed file.
"""
import argparse
from pathlib import Path

import numpy as np

from averagemeout.activation_cache import save_activation_cache
from averagemeout.exp1_axis_data import AXIS_CALIBRATION, load_axis_calibration
from averagemeout.exp1_axis_workflow import frozen_site
from averagemeout.data import OUTPUTS, file_sha256, load_config, write_env


def parser():
    """Takes:
        Nothing.
    Returns:
        argparse.ArgumentParser with the command-line options of this script.
    Purpose:
        Defines the options for the calibration file, probe folder, cache folder, draft mode and overwrite.
    Variables:
        ap: the argument parser being built.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--calibration", type=Path, default=AXIS_CALIBRATION)
    ap.add_argument("--probe-dir", type=Path, default=OUTPUTS / "probes")
    ap.add_argument("--cache-dir", type=Path, default=OUTPUTS / "activations" / "axis_calibration")
    ap.add_argument("--draft", action="store_true", help="extract pending draft texts, without training any measurement")
    ap.add_argument("--overwrite", action="store_true")
    return ap


def run(args):
    """Takes:
        args: parsed command-line options from parser().
    Returns:
        Nothing.
    Purpose:
        Runs the model on every calibration statement, takes its state at the frozen layer, and saves the cache with its provenance.
    Errors:
        FileExistsError when the cache folder is not empty and --overwrite is not set; it stops the run.
    Variables:
        cal: table of calibration statements (text_id, text and labels).
        cfg: the loaded config dictionary.
        site: the frozen probe site (layer, position, validation flag).
        sources: file hashes of the site and binary probe, stored with the cache.
        M: the averagemeout.model module, imported late so it loads the model only when needed.
        tok: the tokenizer.
        model: the loaded language model.
        vectors: one activation vector per statement.
        n_tokens: token count of each rendered statement.
        n: running count of statements, from 1, used for progress messages.
        text: one statement.
        rendered: the statement turned into token ids with the end-of-prompt position.
        index: table of text_id, text and n_tokens saved next to the vectors.
    """
    cal = load_axis_calibration(args.calibration, require_reviewed=not args.draft)
    cfg = load_config(args.config)
    site, _, sources = frozen_site(cfg, args.probe_dir)
    if args.cache_dir.exists() and any(args.cache_dir.iterdir()) and not args.overwrite:
        raise FileExistsError("Axis cache already exists; choose --cache-dir or explicitly --overwrite")
    if args.draft:
        print("DRAFT extraction only: pending calibration meanings are not approved research labels.")
    if not site.get("validated"):
        print("NOT VALIDATED: the original site/probes have not passed their validation gate.")
    from averagemeout import model as M
    tok, model = M.load(cfg)
    vectors, n_tokens = [], []
    for n, text in enumerate(cal.text, 1):
        rendered = M.render(tok, M.BARE, text, cfg)
        vectors.append(M.layer_states(model, rendered["ids"], [site["layer"]], [rendered["prompt_end"]])[0, 0])
        n_tokens.append(len(rendered["ids"]))
        if n % 25 == 0:
            print(f"Extracted {n}/{len(cal)} axis calibration texts", flush=True)
    index = cal[["text_id", "text"]].copy()
    index["n_tokens"] = n_tokens
    save_activation_cache(args.cache_dir, index, np.stack(vectors), cfg, site,
        overwrite=args.overwrite, extra={"source": "axis_calibration", "draft_extraction": args.draft,
            "axis_calibration_sha256_at_extraction": file_sha256(args.calibration),
            "site_sha256": sources["site"], "binary_probe_sha256": sources["binary_probe"]})
    write_env(args.cache_dir, cfg)
    print(f"Saved {len(index)} exact texts at layer {site['layer']} to {args.cache_dir}")


if __name__ == "__main__":
    run(parser().parse_args())

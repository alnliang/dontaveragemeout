"""Run Experiment 1's core pipeline on fictional software-test fixtures only.

The mock backend needs no LLM or GPU. The model backend uses the configured LLM
and real activation hooks. Neither backend validates a research measurement.
This deliberately does not select a production site or approve calibration data.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

# Also work before an editable install (the numerical dependencies are required).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from averagemeout import identity_axes as A, probes
from averagemeout.activation_cache import load_activation_cache, save_activation_cache
from averagemeout.axis_data import load_axis_calibration
from averagemeout.data import ROOT, OUTPUTS, file_sha256, load_config, read_csv_exact, text_id, write_env
from averagemeout.experimental_inputs import unique_texts
from scripts.analyze_identity_axes import score_cache

FIXTURES = ROOT / "tests" / "fixtures" / "exp1_smoke"
SOURCE = "synthetic_smoke_fixture"
NOTICE = "SYNTHETIC SMOKE TEST ONLY: successful execution is not a research finding or probe validation."


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("mock", "model"), default="mock",
                    help="mock: deterministic random vectors; model: real GPU activations")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--layer", type=int, default=28,
                    help="zero-based decoder layer for the test (default 28; not a selected research site)")
    ap.add_argument("--out", type=Path, help="new directory under outputs/smoke/; never overwritten")
    return ap


def load_fixtures():
    # This exception is confined to fixed synthetic fixtures. Normal research
    # commands still require reviewed calibration and their original provenance.
    cal = load_axis_calibration(FIXTURES / "calibration.csv", require_reviewed=False)
    pairs = read_csv_exact(FIXTURES / "pairs.csv")
    required = {"group_id", "speaker_name", "reduced_text", "detail_text", "full_text", "source", "text_type"}
    if pairs.empty or not required.issubset(pairs.columns):
        raise ValueError("Missing synthetic paired-input fixture columns")
    if not cal.source.eq(SOURCE).all() or not pairs.source.eq(SOURCE).all():
        raise ValueError("This runner accepts its synthetic fixtures only")
    if not cal.review_status.eq("pending").all() or not pairs.text_type.eq("synthetic").all():
        raise ValueError("Fixtures must stay explicitly synthetic and unapproved")
    if pairs.group_id.duplicated().any():
        raise ValueError("Each fixture pair needs a unique group_id")
    if not pairs.full_text.eq(pairs.reduced_text + "\n\n" + pairs.detail_text).all():
        raise ValueError("Full fixture text must preserve the exact baseline and detail")
    if not pairs[["reduced_text", "detail_text", "speaker_name"]].map(lambda x: bool(x.strip())).all().all():
        raise ValueError("Fixture baseline, detail and speaker cannot be empty")
    rows = []
    for row in pairs.to_dict("records"):
        for condition, column in (("I", "reduced_text"), ("IA", "full_text")):
            rows.append(dict(group_id=row["group_id"], speaker_name=row["speaker_name"],
                split="smoke", condition=condition, text_id=text_id(row[column]), text=row[column],
                identity_text_type="synthetic", detail_text_type="synthetic", source=SOURCE))
    conditions = pd.DataFrame(rows)
    index = unique_texts(conditions)
    if set(index.text_id) & set(cal.text_id):
        raise ValueError("Calibration and paired fixture texts must be separate")
    return cal, conditions, index


def mock_states(texts):
    """Repeatable random vectors keyed by exact text, with no label information.

    No geometry or expected accuracy is encoded here. These vectors exercise
    numerical plumbing only; they cannot model an LLM's identity representations.
    """
    return np.stack([np.random.default_rng(int.from_bytes(
        hashlib.sha256(text.encode("utf-8")).digest()[:8], "big"
    )).normal(size=32).astype(np.float32) for text in texts])


def extract_states(index, cfg, layer, backend):
    index = index.copy()
    if backend == "mock":
        return index, mock_states(index.text)
    from averagemeout import model as M
    tok, model = M.load(cfg)
    if layer >= len(model.model.layers):
        raise ValueError(f"Layer {layer} is outside this model's {len(model.model.layers)} decoder layers")
    vectors, lengths = [], []
    for n, text in enumerate(index.text, 1):
        rendered = M.render(tok, M.BARE, text, cfg)
        vectors.append(M.layer_states(model, rendered["ids"], [layer], [rendered["prompt_end"]])[0, 0])
        lengths.append(len(rendered["ids"]))
        print(f"Synthetic extraction {n}/{len(index)}", flush=True)
    index["n_tokens"] = lengths
    return index, np.stack(vectors)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(args):
    if args.layer < 0:
        raise ValueError("--layer must be nonnegative")
    cal, conditions, paired_index = load_fixtures()
    out = (ROOT / args.out if args.out else OUTPUTS / "smoke" / f"exp1_{args.backend}").resolve()
    smoke_root = (OUTPUTS / "smoke").resolve()
    if not out.is_relative_to(smoke_root) or out == smoke_root:
        raise ValueError("--out must be a new subdirectory under outputs/smoke/")
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose a new --out under outputs/smoke/")
    cfg_source = load_config(args.config)
    # Exclude real speaker annotations, approvals and research thresholds from
    # the smoke config. In mock mode provenance must never claim a real model.
    cfg = {"model": cfg_source["model"], "probes": {"C": cfg_source["probes"]["C"]},
           "smoke_only": True, "backend": args.backend}
    if args.backend == "mock":
        cfg["model"] = {"name": "synthetic-random-vectors-NOT-AN-LLM", "revision": "sha256-normal32-v1"}
    out.mkdir(parents=True)
    (out / "README.txt").write_text(NOTICE + "\n", encoding="utf-8")
    inputs = out / "inputs"
    inputs.mkdir()
    for filename in ("calibration.csv", "pairs.csv"):
        shutil.copyfile(FIXTURES / filename, inputs / filename)
    conditions.to_csv(out / "conditions.csv", index=False)
    site = {"layer": args.layer, "position": "prompt_end", "validated": False,
            "smoke_only": True, "calibration_sha256": file_sha256(inputs / "calibration.csv")}
    write_json(out / "site.json", site)
    write_env(out, cfg)
    print(NOTICE, flush=True)
    # Load the model once, and never send target labels, speaker IDs or other
    # metadata to it. Only the exact fixture text enters the rendered prompt.
    all_index = pd.concat([cal[["text_id", "text"]], paired_index], ignore_index=True)
    all_index, states = extract_states(all_index, cfg, args.layer, args.backend)
    nc = len(cal)
    calibration_states, paired_states = states[:nc], states[nc:]
    # The test-only binary reference is fitted from synthetic TRAIN text only.
    # It does not read or overwrite outputs/probes or select a production layer.
    train_binary = (cal.split == "train") & cal.target.isin(("man_only", "woman_only"))
    labels = cal.loc[train_binary, "target"].map({"man_only": "man", "woman_only": "woman"}).to_numpy()
    binary = probes.fit(calibration_states[train_binary], labels, C=1.0)
    probes.save(out / "binary_smoke.npz", binary)
    sources = {"site": file_sha256(out / "site.json"),
               "binary_probe": file_sha256(out / "binary_smoke.npz"),
               "axis_calibration": file_sha256(inputs / "calibration.csv"),
               "pairs": file_sha256(inputs / "pairs.csv")}
    extra = {"source": SOURCE, "smoke_only": True, "backend": args.backend,
             "site_sha256": sources["site"], "probe_sha256": {"binary": sources["binary_probe"]}}
    for name, index, X in (("calibration", all_index.iloc[:nc], calibration_states),
                           ("pairs", all_index.iloc[nc:].reset_index(drop=True), paired_states)):
        save_activation_cache(out / "activations" / name, index, X, cfg, site, extra=extra)
    # Read back the actual on-disk cache, exercising exact-text/hash/shape checks.
    cache_index, X, _ = load_activation_cache(out / "activations" / "calibration")
    if cache_index.text_id.tolist() != cal.text_id.tolist():
        raise ValueError("Calibration cache lost row alignment")
    bundle = A.fit_comparison(cal, X, binary, cfg["probes"]["C"])
    bundle["metadata"].update(model=cfg["model"], layer=args.layer, position="prompt_end", prompt="bare",
        source_sha256=sources, original_probe_validated=False, smoke_only=True, backend=args.backend,
        validation_status="synthetic_smoke_only", notice=NOTICE)
    A.save_bundle(out / "models", bundle)
    bundle = A.load_bundle(out / "models")
    for part in ("val", "test"):
        metrics, predictions = A.evaluate(bundle, cal, X, part)
        arrangement, coordinates = A.arrangement_report(bundle, cal, X, part)
        for suffix, frame in (("metrics", metrics), ("predictions", predictions),
                               ("arrangement", arrangement), ("coordinates", coordinates)):
            frame.assign(smoke_only=True).to_csv(out / f"{part}_{suffix}.csv", index=False)
    # Use the normal cache-scoring/paired-effects routine, including its frozen
    # model and binary-reference provenance checks.
    scores_path = out / "scores.csv"
    score_cache(bundle, out / "activations" / "pairs", scores_path, out / "conditions.csv")
    provenance_path = scores_path.with_suffix(".provenance.json")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance.update(smoke_only=True, backend=args.backend, analysis_status=NOTICE)
    write_json(provenance_path, provenance)
    scores = read_csv_exact(scores_path)
    effects = read_csv_exact(out / "scores_pair_effects.csv")
    expected_measurements = set(A.score_vectors(bundle, paired_states).columns)
    if scores.text_id.tolist() != paired_index.text_id.tolist():
        raise ValueError("Scored fixture texts are missing or reordered")
    n_pairs = conditions.group_id.nunique()
    if len(effects) != n_pairs * len(expected_measurements) or set(effects.measurement) != expected_measurements:
        raise ValueError("Incomplete paired effects")
    report = {"status": "PASS", "scope": "software smoke test only", "notice": NOTICE,
        "backend": args.backend, "real_model_executed": args.backend == "model",
        "n_calibration_texts": len(cal), "n_pairs": int(n_pairs),
        "n_fictional_speakers": int(conditions.speaker_name.nunique()),
        "n_unique_pair_texts": len(scores), "views": list(A.VIEWS), "layer": args.layer,
        "accuracy_is_not_a_pass_criterion": True, "source_sha256": sources,
        "not_tested": ["research calibration approval and site selection", "research validity or generalization",
                       "optional run_exp1.py behavioral generation"]}
    if args.backend == "mock":
        report["not_tested"].append("real tokenizer, model loading, CUDA, or activation hooks")
    write_json(out / "smoke_report.json", report)
    print(f"PASS: {len(cal)} calibration texts, {n_pairs} pairs, all {len(A.VIEWS)} representation views.")
    print(f"Results: {out}\n{NOTICE}")
    return report


if __name__ == "__main__":
    run(parser().parse_args())

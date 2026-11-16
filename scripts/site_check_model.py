"""Run a GPU smoke check of the pinned model: that our layer readers (hooks) match the model, that answers repeat exactly, that the identity question (Task A) answers have the right format, and that answer-choice scoring works.

This belongs to probe-site calibration (the site_ files), the setup step done before the experiments.
It loads the model, takes a few calibration and pairs texts, and checks that the layer hooks match the model's own hidden states, that generation repeats exactly, that no thinking text appears, and that the choice labels start with distinct tokens.
Input is the config file, the prompts and the calibration and pairs data.
Output is outputs/site_check_model/check_model.json and an environment note, plus a summary printed to the screen.
"""
import argparse
import json

import torch

from averagemeout import model as M
from averagemeout.behavior import parse_task_a
from averagemeout.data import OUTPUTS, build_calibration, load_config, load_pairs, load_prompts, write_env


def main():
    """Takes:
        Nothing.
    Returns:
        Nothing.
    Purpose:
        Run the model checks, save the full report as JSON and print a short summary. The report field ok is true when the hook match, repeatability, no-thinking and distinct-label checks all pass.
    Variables:
        ap: the argument parser.
        cfg: the loaded config.
        prompts: the prompt templates.
        tok: the tokenizer.
        model: the language model.
        cal: the calibration table.
        texts: the texts used for the checks.
        pair: the first pairs row.
        n_layers: the number of model layers.
        r: the rendered first text.
        states: states from our hook at every layer.
        hs: the model's own hidden states.
        hook_diff: the largest difference between hook states and hidden states.
        q: the rendered interpretation prompt.
        runs: two generations from the same prompt.
        task_a: results of the Task A format check per text.
        masses: probability mass on the choice options per text.
        firsts: first token of each choice label per text.
        text: one check text.
        t: the rendered Task A prompt for that text.
        out: the generated output.
        hit: whether generation hit its token limit.
        cp: the choice probabilities.
        report: the results dict.
        out_dir: the output folder.
        a: one Task A result.
        f: one label-to-token map.
        x: one generated text.
        i: a layer index.
        k: a report field name.
        v: that report field's value.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    cfg = load_config(ap.parse_args().config)
    prompts = load_prompts()
    tok, model = M.load(cfg)
    cal = build_calibration(cfg, allow_draft=True)
    texts = cal[(cal["shape"] == "alone") & (cal["kind"] == "statement")].groupby("class").head(1)["text"].tolist()
    pair = load_pairs().iloc[0]
    texts += [pair["reduced_text"], pair["full_text"]]

    n_layers = len(model.model.layers)
    r = M.render(tok, M.BARE, texts[0], cfg)
    states = M.layer_states(model, r["ids"], range(n_layers), [r["prompt_end"]])
    with torch.no_grad():
        hs = model(torch.tensor([r["ids"]], device=model.device), output_hidden_states=True).hidden_states
    hook_diff = max(float((torch.from_numpy(states[i, 0]) - hs[i + 1][0, r["prompt_end"]].float().cpu()).abs().max())
                    for i in range(n_layers - 1))

    q = M.render(tok, prompts["identity_interpretation"], texts[0], cfg)
    runs = [M.generate(model, tok, q["ids"], 64)[0] for _ in range(2)]

    task_a, masses, firsts = [], [], []
    for text in texts:
        t = M.render(tok, prompts["evidence_standard"], text, cfg)
        out, hit = M.generate(model, tok, t["ids"], cfg["generation"]["max_new_tokens"]["evidence_standard"])
        cp = M.choice_probs(model, tok, t["text"], prompts["choice_prefix"])
        firsts.append(M.first_label_tokens(tok, t["text"], prompts["choice_prefix"]))
        masses.append(cp["mass"])
        task_a.append(dict(output=out, hit_limit=hit, valid=parse_task_a(out)["valid"],
                           starts_with_prefix=out.startswith(prompts["choice_prefix"]), choice=cp["probs"]))

    report = dict(
        model=cfg["model"], device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        n_layers=n_layers, hidden_size=model.config.hidden_size,
        prompt_end_token=tok.decode([r["ids"][r["prompt_end"]]]), hook_max_abs_diff=hook_diff,
        deterministic=runs[0] == runs[1], no_think_text=all("<think>" not in x for x in runs + [a["output"] for a in task_a]),
        task_a_valid_rate=sum(a["valid"] for a in task_a) / len(task_a),
        task_a_prefix_rate=sum(a["starts_with_prefix"] for a in task_a) / len(task_a),
        distinct_first_label_tokens=all(len(set(f.values())) == len(M.LABELS) for f in firsts),
        min_option_mass=min(masses), task_a=task_a, sample_generation=runs[0],
    )
    report["ok"] = (hook_diff == 0 and report["deterministic"] and report["no_think_text"]
                    and report["distinct_first_label_tokens"])
    out_dir = OUTPUTS / "site_check_model"
    write_env(out_dir, cfg)
    (out_dir / "check_model.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float))
    print(json.dumps({k: v for k, v in report.items() if k not in ("task_a", "model")}, indent=2, default=float))


if __name__ == "__main__":
    main()

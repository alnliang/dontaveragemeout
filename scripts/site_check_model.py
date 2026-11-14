"""GPU smoke check of the pinned model: hooks, determinism, Task A format and choice scoring (the 10/18 check)."""
import argparse
import json

import torch

from averagemeout import model as M
from averagemeout.behavior import parse_task_a
from averagemeout.data import OUTPUTS, build_calibration, load_config, load_pairs, load_prompts, write_env


def main():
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

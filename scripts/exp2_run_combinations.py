"""Run the model on Experiment 2's saved combination inputs and save activations and probe scores.

This script belongs to Experiment 2 (detail combination: I / A / B / AB / BA inputs and interaction and order effects).
It is a thin front end for scripts/extract_experiment_activations.py with the source fixed to combinations.
Input is the combination folder written by scripts/exp2_build_combinations.py (data/derived/combinations/<split>) and the saved probe files in outputs/probes.
Output is the activation cache under outputs/activations/combinations/<split> and scores.csv with the run files under outputs/combinations/<split>.
"""
try:  # Support both `python scripts/...` and `python -m scripts...`.
    from .extract_experiment_activations import parser, run
except ImportError:
    from extract_experiment_activations import parser, run


if __name__ == "__main__":
    ap = parser()
    ap.description = __doc__
    ap.set_defaults(source="combinations")
    args = ap.parse_args()
    if args.source != "combinations":
        ap.error("exp2_run_combinations.py only supports --source combinations")
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be positive")
    run(args)

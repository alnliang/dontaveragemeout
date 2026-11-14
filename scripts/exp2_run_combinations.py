"""Run Experiment 2's saved combination inputs; extracts vectors and affine scores."""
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

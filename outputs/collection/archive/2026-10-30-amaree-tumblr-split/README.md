# Pre-split expansion snapshot — 2026-10-30

These files describe the original 431-note benchmark, before Amaree Jael's Tumblr/social-media note (Sheet1 row 126) was split into three. They are historical results, not scores for the current 433-note benchmark. Relative paths below mirror the repository paths before the correction.

- `data/raw/` and `data/expansion/` preserve the original inputs, source links, completed source reviews, and all three completed judge checks.
- `outputs/collection/` preserves picks, selector scores, positional judge candidates, and judgments.
- `outputs/collection_eval/dev/` preserves the old dev scores.

The completed round-3 check remains 41/50 agreement (82%). Both checks of old row 126 were labeled no. The human-review fallback still applies; this input correction does not reset validation. The original judge-check files also remain byte-identical at their usual repository paths. To reproduce old agreement, compare this snapshot's check and judged tables; active `judged.csv` is intentionally absent.

Rebuild current picks/selector inputs, judging and evaluation against the revised benchmark before reporting current scores. Changing the notes can change other narrators' examples, retrieval queries and selector training. No model/API run was made for this correction. Exact-request response caches and transcript embeddings remain at their original paths; unchanged exact-text activation/calibration caches were not moved.

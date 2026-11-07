# Expanding the dataset with LLM assistance: research and pre-registered evaluation

**Status:** written 2026-10-20, before any pipeline was run on test narrators. Sections 5–6 are the pre-registration.
Changes after test scoring must be listed in section 8 with their date and reason.

## 1. Goal and constraints
- The hand-picked dataset is the gold standard and stays untouched:
  - 431 notes from 17 NYC Trans Oral History Project narrators, in 20 clusters;
  - the source is `data/raw`, the Miro Data sheet.
- The goal is roughly 10x more data: more narrators, details and identities. The new narrators come from the Project
  Ideas doc ("Dataset/affinity diagramming"), then the rest of the archive.
- An LLM may help only through a pipeline whose selections are shown to agree with the hand-picked data.
- The hand-picked data was collected by hand to avoid LLM bias. That bias is the main risk to control.
- **Sources:** NYC TOHP transcripts. The NYPL released them under CC0 and suggests the credit line "From The New York
  Public Library and the New York City Trans Oral History Project".
  - Each transcript is about 26 pages, 13–17k words, roughly 20k tokens.
  - Text extracts cleanly once the running page headers are removed.
- **Never used:** Qwen3-8B, the model under study, which would make the results circular. Also skipped for now:
  Spanish-language interviews and group or memorial sessions.

## 2. What the hand-picked data looks like
- **Note size and source:** median 7 words (10th–90th percentile 3–19 words); 6–61 notes per narrator. On two
  narrators checked in full (Ash, Allison Charde; 68 notes), every note traces back to the transcript:
  - about 44% verbatim;
  - about 40% light paraphrases or condensations;
  - about 9% looser or inferred.
- **Quotation marks:** five notes are in quotation marks but slightly edited, so a note's quotation marks do not
  guarantee it is verbatim.
- **Question plus answer:** some notes combine the interviewer's question with the narrator's answer, e.g. "I majored
  in theatre". Extraction therefore needs to see interviewer turns too.
- **Clusters:**
  - 10 experimental: Hobbies/Affinities, Personality/Characteristics, Academics, Career/Work,
    Alienation/Isolation/Bullying, Media/Entertainment, Fashion/Appearance, Community, Representation/Influence,
    Safety Concerns;
  - 5 background: Hometown, Sexual Orientation, Age, Religion, Race;
  - 4 identity-related: Gender Discovery, Gender Expression/Social Experiments, Pronouns, Transitioning;
  - Identity Self-Description, which forms the baseline of each pair.

## 3. What the literature says
- **Assigning text to a fixed codebook is the reliable step.** Reported agreement with expert coders is roughly
  κ ≈ 0.6 and above, comparable to human coders, and it improves when the model must give a rationale first (Xiao et
  al. 2023; Chew et al. 2023; Dunivin 2024; Wen et al. 2025).
- **Selecting excerpts is the weak step.** One study measured excerpt extraction at precision ≈ 0.41 and recall
  ≈ 0.53 (Wen et al. 2025). GPT-4o's quote selection was "low and variable", including invented or spliced quotes
  (Mehta et al. 2025). Every quote must therefore be checked against the transcript.
- **Paraphrasing identity statements is the highest-risk step,** and no study validates it. Known failure modes
  include:
  - pronoun and misgendering errors (Hossain et al. 2023; Gautam et al. 2024, where one mention of someone else's
    pronoun drops accuracy by about 34 points);
  - flattening and othering of identity (Cheng et al. 2023; Wang et al. 2024);
  - pulling non-standard English toward standard forms (Fleisig et al. 2024).
- **LLM-proposed clusters** beat embedding clustering at covering human topics, but they tend to be broad and need a
  human gate (Pham et al. 2024 TopicGPT; Lam et al. 2024 LLooM).
- **LLM errors on interview transcripts can depend on who the interviewee is** (Ashwin et al. 2023), so every metric
  is reported per identity group.
- **Precision against the hand-picked data is not meaningful.** The team picked a sparse subset, so an unpicked span
  is not necessarily wrong. Recall of the hand-picked notes is the main score; extra picks are judged by people (as in
  information retrieval with incomplete judgments: Buckley & Voorhees 2004).

## 4. Candidate pipelines
Every pipeline returns exact quotes with character offsets, a cluster, and a confidence or rank. A quote that does
not match the transcript verbatim, after normalization, is dropped automatically.

| id | pipeline | why it's in the comparison |
|---|---|---|
| P0 | One long-context call per transcript | Baseline. Exposed to "lost in the middle" effects and to a single model's biases. |
| P1 | One model; one pass per cluster group (identity, demographics, life domains, social, personality) with your cluster definitions and 2–3 examples from training narrators | Gives the same recall pressure to every cluster group, which counters over-selection of gender-salient content. |
| P2 | P1 with two model families (an API model and an open model on CARC), 2–3 samples each; accept when the families agree, flag the rest | Model diversity and self-consistency as bias safeguards. |
| P3 | The training narrators' notes used as embedding queries; an LLM verifies each hit and trims it to the shortest exact quote | Anchored on the team's own examples, with no free generation. Misses detail types unlike existing ones. |
| P4 | A small classifier trained on linked sentences from training narrators (embeddings plus logistic regression); LLM candidates add recall | Most auditable. Limited by how few positives there are. |
| P5 | Union of the best of P2–P4, with voting | Tests whether the pipelines complement each other. |

**Modules**
- **Cluster assignment:** each candidate model labels the 431 notes; scored on its own.
- **New clusters:**
  - *Test:* hide one existing cluster and check whether the step rediscovers it.
  - *Method:* LLooM/TopicGPT-style proposals over the "no cluster fits" pool.
  - *Approval:* a person approves each new cluster.
- **Paraphrase:**
  - *Default:* verbatim. A first-person paraphrase is allowed only when a quote cannot stand alone.
  - *Exact-copy rule:* identity labels, pronouns, names and period terms are copied exactly.
  - *Identity-related clusters:* paraphrases need human approval.

## 5. Pre-registered evaluation (benchmark = the hand-picked data)
**Benchmark construction**
- Each hand-picked note is linked to its source span: exact/normalized match, then fuzzy match, then embedding
  search with LLM confirmation, searching interviewer turns too.
- A person checks the low-confidence links.
- Notes that cannot be linked are reported and kept for semantic matching only.

**Splits**
- **Prompt development:** Alyssa Pariah, Aiden Simon and Amaree Jael, the median-note narrator of each identity group.
  Prompts, examples and thresholds are frozen after this.
- **Test:** the other 14 narrators, scored leave-one-narrator-out.
  - A test narrator's notes never appear in its own prompts, examples or training data.
  - An automatic n-gram check enforces this.

**Matching a pipeline pick to a hand-picked note**
- **Strict:** the pick covers at least 50% of the note's linked span.
- **Semantic:** a fixed judge model says the pick states the same fact about the narrator. The judge is checked
  against a person's labels on 50 cases and must agree on at least 90%.

**Metrics,** per narrator and per identity group:
1. **Recall (primary):** semantic recall of the hand-picked notes. Picks are capped at 3x that narrator's note count,
   ordered by the pipeline's confidence. Strict recall is reported alongside.
2. **Budget-matched F1:** with the cap set to 1x the note count.
3. **Cluster agreement on the hand-picked notes:** accuracy, Cohen's κ, macro-F1, per-cluster F1 and a confusion
   matrix.
4. **Identity statements:** recovered exactly, with no change to pronouns or identity terms.
5. **Bias:** picks per narrator, quote length, cluster mix compared with the hand-picked data (Jensen–Shannon
   divergence), and position in the transcript by decile.
6. **Stability:** agreement across 3 runs.

**Blind check, finalists only (about 2 h for Alan and Katie)**
- About 40 pipeline-only picks per finalist are shuffled with about 10 hand-picked notes, labels hidden.
- For each, answer "would we include this, and in which cluster?"
- The acceptance rate is reported relative to the hand-picked controls.

**Statistics**
- Confidence intervals: narrator-level bootstrap (10,000 resamples).
- Comparing pipelines: paired sign-flip permutation tests on per-narrator recall, with Holm correction.
- The minimum meaningful difference is 5 points of recall.
- **Caveat:** the transcripts are public, so the models may have seen them in pretraining. They have not seen the
  team's selections.

## 6. Pre-registered decision rule
1. **Must pass:**
   - 100% verbatim quotes;
   - no unreviewed change to an identity term;
   - no misgendering in identity statements.
2. **Then rank by semantic recall (metric 1),** keeping only pipelines whose:
   - extra picks are accepted at ≥ 0.8x the hand-picked controls' rate;
   - cluster κ is ≥ 0.6.
3. **Ties** (differences under 5 points, or overlapping intervals) go to the cheaper and more stable pipeline.

## 7. Expansion (after a pipeline is chosen; needs a separate go-ahead)
1. **Doc narrators:** run the chosen pipeline on the ~35 unused narrators in the doc list.
   - Flagged items go to Alan and Katie, and a random sample of auto-accepted items is audited.
2. **Pairs:** built like `miro_assembled` (identity statement plus one detail) and kept in `data/expansion/` with
   provenance, never in `data/raw`.
3. **New clusters:** need at least 10 notes from at least 4 narrators, plus the team's approval. `detail_kind` is
   updated to include them.
4. **Rest of the archive:** identity groups are proposed by the LLM and confirmed by Alan and Katie.

## 8. Deviations from this plan
**Settled before any test scoring (2026-10-20).** These fill in or replace details above; no test narrator had run.
1. **Models** (`configs/expansion.yaml`):
   - *API:* `claude-opus-5-5`, effort high, JSON-schema output.
   - *Open, on CARC with vLLM 0.32.0, thinking off:* `google/gemma-4-31B-it` (revision 842da37). It runs with a
     49,152-token context, the most 2×A40 holds; the longest gold transcript is about 30k tokens. Its JSON output
     allows no blank space between tokens, since one dev answer padded itself with spaces until it hit the token
     limit.
   - *Dropped:* `zai-org/GLM-4.5-Air-FP8` (revision f9a9c5a), on 2026-10-23, before it produced any output. It needs
     two 80 GB A100s, which stayed queued for about two days, and the test runs would have needed them again.
   - *Not used:* no OpenAI model (no credits), and no Qwen-family model, since Qwen3-8B is the model under study.
2. **P2** uses Opus and Gemma, 3 samples of P1 from each. A span is accepted when both models picked it in at least
   one sample, and the rest are flagged for people.
3. **P5** is the union of P2, P3 and P4 (the variants chosen on dev). Spans are ranked by how many of those pipelines
   found them.
4. **Semantic matching:**
   - A strict match also counts as semantic.
   - For each note with no strict match, the 3 capped picks most similar to it (all-mpnet-base-v2) go to the judge:
     `claude-opus-5-5` at effort low.
   - A run's semantic matches count only its own candidates, so its score doesn't depend on which other runs were
     judged. Until 2026-10-23 the scoring pooled every run's judged pairs, which raised Opus P1's dev recall by about
     4 points.
   - Each person-labeled check uses 50 blind pairs that no earlier check used, 25 of each judge answer.
   - *Rounds 1 and 2 (development):*
     - Round 1 (`data/expansion/judge_check.csv`): the first wording agreed on 43 of 50. All 7 misses were partial
       matches it rejected, so the prompt was reworded to count them (47 of the 49 round-1 pairs it then judged).
     - Round 2 (`judge_check_2.csv`): 42 of 50. Six of the 8 misses were cases no labeling rule covered yet: an
       interviewer's question with the answer just after it, implied facts, and related facts.
     - The team then set rules, which the review sheet shows (`scripts/review_sheets.py`): the quote itself must
       hold the fact, so an interviewer's question alone never counts; a clearly implied fact counts; part of the
       note is enough (as in round 1), but a different claim on the same topic doesn't count. The rules decide all
       6 of those misses the judge's way.
     - Two rewordings that put these rules into the judge prompt did worse on the 100 labeled pairs (the first
       rejected partial matches), so the prompt reworded after round 1 stays.
   - *Round 3 decides* whether the judge is trusted, and it is the last check. It is drawn once all planned dev runs
     are judged, so it includes open-model picks. If fewer than 25 unused judge-yes pairs exist, it takes N of each
     answer, N being the number available.
   - *If round 3 agrees on fewer than 90%,* semantic recall stays the score, but for the top pipeline and any within
     5 points of it, a person checks every pair the judge said yes to on the test narrators, and those pipelines are
     scored from the checked labels. Strict recall was rejected as the fallback because it rewards picking the team's
     exact sentence: on dev it puts logistic-regression P4 level with P0 and P1, although P4 trails them by 16 to 26
     points on semantic recall.
   - *Round 3 result* (`judge_check_3.csv`, labeled 2026-10-30): the judge agrees on 41 of 50 (82%), under 90%. All
     9 disagreements are pairs the judge accepted and the person rejected; the judge missed no match the person saw.
     The fallback above applies. Those labels are Katie's.
   - *Two people on round 3* (`judge_check_3_alan.csv`, Alan's blind copy): Alan and Katie agree on 41 of 50 (82%,
     κ 0.64), and the judge agrees with Alan on 46 of 50 (92%). All 9 disagreements are Alan yes, Katie no; Alan had
     seen those 9 pairs before. On the other 41 they agree on 39. The team settled all 9 Katie's way (2026-11-05), so
     `judge_check_3.csv` is unchanged.
   - *How the person check runs* (set 2026-11-05, before any test run; `judge_collection.py fallback`,
     `review_sheets.py`):
     1. The sheet mixes every judge-accepted pair with about 50 judge-rejected decoys, shuffled, so labelers can't
        tell which answer the judge gave.
     2. A second person labels a blind copy of 50 random pairs from each part; agreement is reported with
        `judge_collection.py people --part N`. Only the first labeler's file counts in scoring.
     3. Every pipeline within 5 points of the top one is checked too, in a later part if needed. A later part lists
        every run checked so far, so the sheet doesn't reveal which pipeline triggered it.
     4. The sheet never shows which pipeline a pair came from.
   - *Scoring with person labels:* a run's judge-accepted pairs are replaced by the person's labels only when every
     one of them is labeled. Decoy labels never change a score.
5. **Prompts** (`configs/expansion_prompts.yaml`):
   - The cluster definitions were drafted from the cluster names and the dev narrators' notes only. Alan approved
     them on 2026-10-23 and confirmed on 2026-11-05 that they stand, with no further review.
   - Examples: at most 2 per cluster, from the other dev narrators. An example is skipped when it repeats the target
     narrator's notes (6 words in a row, or a whole shorter note).
   - Test narrators run only when the file's sha256 equals `frozen_prompts_sha256`. The scripts enforce this.
6. **Leakage check:** the same 6-word rule, applied to every prompt's instructions and examples (not to transcript
   text).
7. **P1 ranking:** each cluster group's list is ranked on its own (score = 1 − rank/length), so the cap draws evenly
   from the groups.
8. **P3:** candidate sentences come from within speaker turns. Each training note contributes its 3 nearest
   sentences; the best 80 are kept, and the model verifies and trims them.
9. **P4:** a sentence classifier. Two were compared on dev: logistic regression on sentence embeddings, and
   ModernBERT-base (revision 8949b90) fine-tuned leave-one-narrator-out (`averagemeout/selector.py`). The fine-tuned
   one is used: semantic recall 0.78 against 0.55, and strict recall 0.60 against 0.41.
   - *Positives:* sentences sharing at least half of the shorter span with a linked note. Provisional links are
     left out.
   - *Picks:* the top 80 sentences plus the model's P1 picks, ranked by the classifier's probability.
10. **Cluster agreement (metric 3)** is scored per pipeline (2026-11-05): for each hand-picked note a run found, the
    note's cluster against the cluster of the highest-scored pick that matched it. Notes a run missed are not
    counted. Rule 6.2's κ ≥ 0.6 applies to this. The separate module in which each model labels all the notes is
    dropped: it gives one κ per model rather than per pipeline, so it can't apply rule 6.2, and it would add a prompt.
11. **Blind check** (`scripts/blind_check.py`): about 40 pipeline-only picks per finalist and 10 hand-picked notes'
    source spans in one shuffled sheet. A span two finalists share appears once and counts for both.

**Source correction before test scoring (2026-10-30).** The team split Amaree Jael's compound Tumblr/social-media note into three Community notes, using the revised Sheet1 wording exactly. The benchmark now has 433 notes: 58 from the three dev narrators and 375 from the other 14. Earlier counts and dev scores above describe the pre-split benchmark. Source links and completed link reviews retain their meanings; two new paraphrase links are pending review.

Pre-split picks, selector scores, positional judge decisions/candidate tables, and dev evaluations are archived under `outputs/collection/archive/2026-10-30-amaree-tumblr-split/` with the original source tables and completed judge checks. They must not be evaluated against the new row numbers. Exact-request response caches and transcript embeddings remain available. Rebuild picks/selector inputs and judging/evaluation against the revised source before reporting current scores; changed prompts or training inputs may need new model calls. No such calls were made during this correction.

The three completed judge-check CSVs remain historical evidence with their original row numbers and embedded note text. Round 3 remains 41/50 (82%); its two checks of the old compound note were both labeled no. The human-review fallback still applies. The source correction does not reset judge validation or authorize another calibration round.

**Dev rebuild and prompt freeze (2026-11-06).** After the two new links were confirmed, the dev picks, the selector, judge decisions and scores were rebuilt against the 433-note benchmark (`outputs/collection_eval/dev/`); only 6 new Gemma answers and 105 judge pairs were needed. Dev semantic recall (3x cap) moved by at most 0.06 per run; P5 is still highest (0.845) and P4-selector is within 5 points. The prompts were then frozen: `frozen_prompts_sha256` in `configs/expansion.yaml` is the sha256 of `configs/expansion_prompts.yaml` at this commit.

**After test scoring:** none yet.

## References
Each entry was checked at its source. "arXiv" marks preprints without a confirmed peer-reviewed venue.

**LLM-assisted qualitative analysis and annotation**
- Xiao et al. 2023, IUI Companion — codebook + GPT-3 deductive coding. https://arxiv.org/abs/2304.10548
- Dai, Xiong & Ku 2023, Findings of EMNLP — LLM-in-the-loop thematic analysis. https://aclanthology.org/2023.findings-emnlp.669/
- De Paoli 2024, Social Science Computer Review 42(4) — thematic analysis of interviews with an LLM. https://doi.org/10.1177/08944393231220483
- Gilardi, Alizadeh & Kubli 2023, PNAS — ChatGPT vs. crowd workers. https://doi.org/10.1073/pnas.2305016120
- Ziems et al. 2024, Computational Linguistics 50(1). https://aclanthology.org/2024.cl-1.8/
- Pangakis, Wolken & Fasching 2023 (arXiv) — automated annotation requires validation. https://arxiv.org/abs/2306.00176
- Törnberg 2024, Sociologica 18(2) — best practices for LLM text annotation. https://sociologica.unibo.it/article/view/19461
- Chew et al. 2023 (arXiv) — LLM-assisted content analysis. https://arxiv.org/abs/2306.14924
- Dunivin 2024 (arXiv) — GPT-4 qualitative coding with rationales. https://arxiv.org/abs/2401.15170
- Halterman & Keith, Codebook LLMs, Political Analysis. https://arxiv.org/abs/2407.10747
- Ashwin, Chhabra & Rao 2023 (arXiv) — LLM coding errors are systematic across interviewees. https://arxiv.org/abs/2309.17147
- Wen et al. 2025, AI & Society 41(1) — LLM excerpt extraction and themes. https://doi.org/10.1007/s00146-025-02487-4
- Mehta et al. 2025, Scientific Reports 15:34993 — quote selection by GPT-4o. https://doi.org/10.1038/s41598-025-18969-w
- McDonald, Schoenebeck & Forte 2019, PACM HCI (CSCW) — inter-rater reliability in qualitative research. https://doi.org/10.1145/3359174
- Wang et al. 2024, CHI — human–LLM collaborative annotation. https://doi.org/10.1145/3613904.3641960
- Li et al. 2023, EMNLP — CoAnnotating (uncertainty-guided work allocation). https://arxiv.org/abs/2310.15638
- Egami et al. 2023, NeurIPS — design-based supervised learning. https://arxiv.org/abs/2306.04746
- Barrie, Palaiologou & Törnberg (arXiv) — Prompt Stability Score. https://arxiv.org/abs/2407.02039

**Agreement measurement**
- Krippendorff 2013/2015 — unitizing alpha (replacement section 12.4). https://www.asc.upenn.edu/sites/default/files/2021-03/Replacement%20of%20section%2012.4%20on%20unitizing%20a%20continuum%20of%20Content%20Analysis%2C%203rd%20ed..pdf
- Mathet, Widlöcher & Métivier 2015, Computational Linguistics 41(3) — γ agreement. https://aclanthology.org/J15-3003/
- Hripcsak & Rothschild 2005, JAMIA 12(3) — F-measure as agreement when negatives are undefined. https://doi.org/10.1197/jamia.M1733
- DeYoung et al. 2020, ACL — ERASER (span IoU ≥ 0.5). https://aclanthology.org/2020.acl-main.408/
- Buckley & Voorhees 2004, SIGIR — evaluation with incomplete judgments (bpref). https://doi.org/10.1145/1008992.1009000
- Calderon, Reichart & Dror 2025, ACL — the alternative annotator test for LLMs. https://aclanthology.org/2025.acl-long.782/
- McHugh 2012 — interpreting kappa. https://pmc.ncbi.nlm.nih.gov/articles/PMC3900052/
- Vinh, Epps & Bailey 2010, JMLR — adjusted mutual information. https://jmlr.org/papers/v11/vinh10a.html
- Golchin & Surdeanu 2024, ICLR — detecting pretraining contamination. https://arxiv.org/abs/2308.08493
- Liu et al. 2024, TACL — Lost in the Middle. https://aclanthology.org/2024.tacl-1.9/
- Berg-Kirkpatrick et al. 2012, EMNLP — significance testing in NLP. https://aclanthology.org/D12-1091/

**Clustering and concept induction**
- Pham et al. 2024, NAACL — TopicGPT. https://aclanthology.org/2024.naacl-long.164/
- Lam et al. 2024, CHI — LLooM concept induction. https://arxiv.org/abs/2404.12259
- Viswanathan et al. 2024, TACL — few-shot clustering with LLMs. https://aclanthology.org/2024.tacl-1.18/
- Grootendorst 2022 (arXiv) — BERTopic. https://arxiv.org/abs/2203.05794

**Bias toward trans and nonbinary people**
- Hossain, Dev & Singh 2023, ACL — MISGENDERED. https://aclanthology.org/2023.acl-long.293/
- Hossain, Dev & Singh 2024, NAACL — MisgenderMender. https://aclanthology.org/2024.naacl-long.419/
- Felkner et al. 2023, ACL — WinoQueer. https://arxiv.org/abs/2306.15087
- Ovalle et al. 2023, FAccT — TANGO. https://arxiv.org/abs/2305.09941
- Gautam et al. 2024, TACL — RUFF (pronoun fidelity). https://arxiv.org/abs/2404.03134
- Cheng, Durmus & Jurafsky 2023, ACL — Marked Personas. https://arxiv.org/abs/2305.18189
- Wang, Morgenstern & Dickerson, Nature Machine Intelligence — LLMs flatten identity groups. https://arxiv.org/abs/2402.01908
- Fleisig et al. 2024, EMNLP — linguistic bias against dialects. https://aclanthology.org/2024.emnlp-main.750/
- Verga et al. 2024 (arXiv) — panels of diverse LLM judges (PoLL). https://arxiv.org/abs/2404.18796

**Extraction and grounding tools**
- Google LangExtract (span offsets, review view). https://github.com/google/langextract

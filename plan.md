# Plan

Sections Question to Controls and Limitations below are filled from drafts/plan.md (status as of Tue 2026-10-13); (extra) = my own addition, not from a source; (unverified) = still needs checking. Conflicts between this text and later results are flagged in log.md (2026-10-22), not edited here.

## Question
(from Oct 12-13 drafts)
Is a novel idea one that makes the rest of its field easier to predict?
Operationalisation: Schmidhuber 2008 defines interestingness as the first derivative of compressibility, i.e. progress in compression (Eq. 1, Eq. 5). Our version: how many bits does an idea save when predicting text of its field?

## Measure definition
(from Oct 12-13 drafts; the draft heading was "Measure definition (draft)")
- **Model M**: fixed, with a training cutoff before the idea's date. (extra, unverified) Pythia or GPT-Neo (Pile, about 2020) could fit ICLR 2022/23 ideas. Check the cutoff before relying on it.
- **Idea x**: the three-part `research_idea` (objective, problem_statement, solution_approach) as given in RINoBench.
- **Evaluation set E**: title + abstract of same-field papers published AFTER the idea's date. Exclude the idea's own paper and anything above an embedding-similarity threshold to the idea. Recalibrate the threshold; Bao et al. used MPNet cosine 0.82, but that was calibrated for a different task.
- **Score**: mean over E of [NLL_M(e) minus NLL_M(e | idea in context)], per token. Both numbers use the same data, as Schmidhuber stresses (Sec. A.5, p. 19).
- **Secondary operationalisation**: KL between M's predictions before and after the idea (Schmidhuber Sec. 3.3, "Bayesian surprise").
- **Why held-out**: if E contains or paraphrases the idea, the model scores well by copying it, which tells us nothing about the field (point raised by a reviewer on Slack, Oct 13).

## Data
(from Oct 12-13 drafts)
- RINoBench (see rinobench-data.md): 1,381 ICLR 2022/23 ideas, 1-5 novelty labels, 1,104 train / 277 test.
- E is NOT in RINoBench. Related works are per-paper citations, not a field corpus.
- **E design (decided Oct 13, not built):** ICLR 2024 titles and abstracts from the OpenReview API (check rate limits and terms first). For each idea, take the 20 most similar 2024 abstracts by sentence-embedding similarity, dropping near-paraphrases above a threshold chosen from the similarity distribution. Random 2024 papers would mostly be unrelated to the idea and give noise around 0. Selecting by similarity brings topic popularity back in, which is why the topic-only control is required.
- **Model rule:** model cutoff < idea date < E. Current model: EleutherAI/pythia-160m (revision 50f5173d), trained on the Pile (not deduplicated). The card gives no cutoff date; around 2020 is from memory (unverified). A 2024-25 model would not work with these labels: it has likely read the ICLR 2022/23 papers and their follow-ups, so every idea would look already known.
- Later upgrade: a stronger model with a documented pre-2022 data cutoff (extra, unverified candidate: OLMo family). Newer ideas + newer model + newer E is a separate replication that needs new labels.
- Idea date comes only from `venueid` (2022 or 2023). Evaluate per year.
- Never put `novelty_reasoning` or `novelty_score` in the model's input.

## Baselines
(from Oct 12-13 drafts)
All from Bao et al. SI A.12, scored against the same labels:
- conditional perplexity of the idea given context
- semantic distance (1 minus cosine, MPNet)
- length-normalised cross-entropy
- NLI-based score
- 2-gram and 3-gram novelty
Reference points from Bao et al. Fig. 4c (pairwise accuracy on their task, not ours): semantic distance 0.55, perplexity 0.55, entropy 0.54, NLI 0.51, 2-gram 0.49, 3-gram 0.34; their trained reward models 0.64 to 0.69; OpenReview human-reviewer agreement 0.61. (extra, my judgment) A realistic target for an unsupervised measure is 0.55 to 0.60.
Trivial-feature baselines (leakage test, train only, done Oct 13). Combined 5-fold CV logistic regression on venue year, related-work count, idea length and related-work years, AUROC low (1-2) vs high (4-5), bootstrap 95% CI (1,000 resamples, seed 0):
- All: 0.592 [0.551, 0.632]
- 2022: 0.635 [0.567, 0.696]
- 2023: 0.545 [0.494, 0.600] (includes chance)
Best single feature: solution-approach length, 0.58 overall, 0.63 in 2022.
**Bar for our measure: clearly above about 0.63 overall** (the top of the CI), and it must add something beyond length (report its correlation with idea length, and its AUROC with length controlled).

## Controls
(from Oct 12-13 drafts)
- Random idea of matched length (and matched three-part structure) from another field.
- Token-shuffled copy of the idea.
- An old, well-known idea from the same field.
- **Topic-only control (added Oct 13):** a prefix that only names the idea's topic (e.g. keywords from its problem statement), token-length matched to the real idea. Main score = real-idea gain minus topic-only gain. Reason: a broad, popular topic could make follow-up papers easier to predict whatever the idea (Slack critique, Oct 13); and in the pilot, real beat random on 20/20 ideas mostly through topic overlap.
- Within-subtopic comparison and a citation-count baseline, for the same reason (planned).
- Report the score as a z-score against the control distribution.
- Garbage and shuffled ideas should score about 0. (extra) This is a sanity check.
- Pilot finding: shuffled is a harsh control (strongly negative because it is off-distribution, not just unhelpful). Random same-length scientific text is the better priming control; it scored about 0.

## Limitations
(from Oct 12-13 drafts)
- In-context conditioning measures conditional information, not learning. Say so.
- "Predictive" here means predicting the text of other papers, not experimental outcomes. Text prediction can track shared vocabulary and topic. (A colleague's verifier project makes this distinction clear.)
- RINoBench is ICLR 2022/23, ML only. Results do not transfer to other fields without checking.
- Labels are reviewer opinions, binned to 5 ordinal classes. No continuous score is released.
- Survivorship: RINoBench keeps only examples whose novelty arguments are grounded in the idea and the cited abstracts (extra, my inference from the quality filter).
- Ideas are LLM rewrites (GPT-OSS-120B) built from reviewer summaries, so reviewer framing may leak into the idea text.
- LM-based predictability may undervalue ideas that negate the field, since LLMs are weak at null and negating claims (Bao et al.). (extra)
- Prior art not fully checked: Zhang & Evans 2025 (abstract only), Herrmann 2026 (not opened).

## Kill criterion
TODO. Not filled from the draft: drafts/plan.md has only "TODO. Decide with Jay. (extra, candidate) If the score does not separate real ideas from the matched-length controls, or does not beat the trivial-feature baselines on train, stop and rethink." The kill criteria actually in force are in the Experiment 2 and Experiment 3 subsections below.

## Frozen choices
Frozen choices (fixed Tue Oct 13, before any scoring on the real E)
Do not change these after seeing scores. Any later change must be logged with its reason, and the frozen result reported alongside.

* Later-papers pool: all 7,404 ICLR 2024 submissions (2,260 accepted, 3,430 rejected, 1,661 withdrawn, 53 desk-rejected), downloaded by hand from OpenReview, kept local.
* Paraphrase threshold: MiniLM cosine 0.80. Any 2024 abstract at or above it is excluded for that idea (35 of 8.2M pairs). Basis: in 5 sampled pairs per band, 0.85+ pairs were all the same work and all rejected 2024 submissions (resubmissions); the 0.80-0.85 band (25 pairs) looked like different papers in the sample but is too thin to rule out resubmissions; 0.70-0.80 were related but different papers. Known gap: a resubmission with a rewritten abstract can sit below any threshold (own-title matching skipped for now).
* Selection: primary E = top 20 by MiniLM (all-MiniLM-L6-v2) cosine after the threshold. Robustness E = top 20 by TF-IDF cosine (unigrams + bigrams, English stop words, sublinear tf) after the same threshold. The two share 6.2 of 20 on average, so a result must hold under both.
* Primary score: mean NLL drop on E from the real idea minus the drop from the topic-only prefix (TF-IDF problem-statement keywords, about 62 tokens, not padded).
* Other conditions reported: real (full length), shuffled, random (full length), random_short (truncated to topic-only length).
* Model: EleutherAI/pythia-160m, revision 50f5173d, CPU.
* Runs: 100-idea smoke test (25 per low/high × year cell), then 300 (75 per cell). Train only; test.json untouched.
* Metric: AUROC, low (1-2) vs high (4-5), bootstrap 95% CI (1,000 resamples). Bar: above about 0.63 overall (top of the trivial-feature CI).
* Required reports: both E's; with and without the bottom 10% of ideas by mean top-20 MiniLM similarity; E split into accepted vs rejected/withdrawn; correlation with idea length; mean top-20 similarity covariate AUROC; runtime.

#### Experiment 1: the copied-token rule as implemented (documented Thu 2026-10-22 from `src/score_ideas.py` lines 119-121, 166-175, 239 and 247; this describes the code as it ran in Experiments 1 and 2, it is not a new or changed choice)
* Level: word match, not token-id match. An abstract token is "copied" (flag 1) if the lowercase `[A-Za-z0-9]+` word containing its first non-space character also occurs in the idea's word set; flag 0 if that word does not occur; flag -1 if the token does not start inside such a word (punctuation, non-ASCII), and then it is in neither group.
* Idea word set: `set(re.findall(r"[A-Za-z0-9]+", idea_text.lower()))`, where idea_text = objective + problem_statement + solution_approach. It is computed against the idea only (not the prefix, so the same flag is used for real and topic_only), as a bag of words with no position.
* Case: both sides lowercased. Stopwords and digits: NOT removed, so "the", "of" and numbers count as copied if they occur in the idea. Stemming: none ("model" and "models" differ). Hyphens, apostrophes and non-ASCII letters split words.
* Subwords: every BPE subword of a word inherits that whole word's flag. Only the first 256 abstract tokens are scored (ABSTRACT_BUDGET, line 40).
* `report_scores.py` uses flag 0 as "non-copied" and flag 1 as "copied". Its per-abstract word-overlap analysis uses a different set (`content_words`, lines 64-66: stop words and pure digits removed). Experiment 3 names this rule T-old (see its tiers T0 to T2).

### Experiment 2 (frozen Tue Oct 13, before any scoring with the larger model)
Same frozen design as above except the model and the primary score below. Any later change must be logged with its reason, and the frozen result reported alongside.

* Model: EleutherAI/pythia-1.4b (same Pile data as pythia-160m), fp32, on the laptop GPU (RTX 5050, 8 GB).
* Same 300 train ideas, both E's (MiniLM primary, TF-IDF robustness), same conditions (real, topic_only, shuffled, random, random_short), same threshold (0.80) and same seeds.
* Primary score: real − topic_only on NON-copied tokens only (abstract tokens whose word is not in the idea). The full-token score is also reported.
* Kill criterion: KILL the in-context measure if the non-copied primary AUROC 95% CI includes 0.5 under both E's.
* Diagnosis: |non-copied mean| < 0.01 nats/token in both groups = copying only; >= 0.01 = uses content but it doesn't track novelty.
* Hardware and precision: separate CUDA venv (`.venv-cuda`), CPU venv untouched. Abstract batch size is reduced (down to 1) before any precision change. If fp32 still does not fit, use fp16, log it, and rerun the parity check in fp16.
* Parity check before the 1.4b run: pythia-160m on GPU, fp32, 5 ideas already scored on CPU; report the max difference from the CPU NLLs.
* Pinned model revision: pythia-1.4b fedc38a16eea3bd36a96b906d78d11d2ce18ed79.

## Horizon toy
Separate from the interestingness pipeline (no test.json, data/ or src/score_ideas.py). Code, results and plots in `experiments/horizon_toy/`. Deep linear net, prediction horizon A vs internalization (after Ratzon & Barak, arXiv 2511.09290); the readings and the full pre-declared procedure are in log.md (Week 2, 2026-10-19), written before any run.

* Step 1: exact reproduction, `python toy_horizon.py --A 1 2 3 5 8 10 14 20 --L 6 2 --seeds 5 --out results/main.jsonl`, no code change; stop and report on any disagreement above 0.1 with the reference cells.
* Step 2a: `--opt sgd`, lr from {0.03, 0.1, 0.3, 1.0} chosen by train metrics only. Step 2b: held-out accuracy vs fixed N for A in {3,5,8,14}, N in {75,130,178,270}, 10 seeds. Step 2c: S=60, A in {2,4,6,10,16,24,30}, 5 seeds, smallest A with held-out accuracy >= 0.9.
* Any control added after the first result is labelled POST HOC.

Status (2026-10-19, all runs finished; details and numbers in log.md Week 2 and `experiments/horizon_toy/results/horizon_step2_analysis.txt`):
* Step 1 reproduced the reference (no cell off by more than 0.012).
* 2a: dropped by decision (option 3). The protocol (fixed lr, <= 20,000 epochs, gain 0.4, L=6) does not train large-A nets with plain GD; the paper's GD runs use up to 100k epochs with an adaptive lr and that was not tested; reading (a) not assessed. Reason: our real runs use AdamW, so this only tests the paper's theory.
* 2b: at equal N larger A is worse (not covered by the pre-declared readings, so POST HOC); equal N is not equal coverage.
* 2c: the declared S=60 config does not train (no A reaches 0.9). POST HOC width/epoch controls: no config trains every A; only H=48 / 6000 epochs reaches 0.9, at A=6 (A/S 0.100, bracket 0.067-0.100) vs 0.100-0.167 at S=30. Reading (c) not cleanly assessed.
* Tooling: `run_parallel.py` with `--resume` and optional in-run checkpoints (`--ckpt-dir`), tested by `test_resume.py`.
* Unverified: Step 1 reference numbers, the paper's A_thresh/S read by eye, and that the S=60 failure is optimisation budget rather than capacity.

## Experiment 3 (frozen Thu Oct 22, 2026, before any code)

Status: PLANNED. Do not edit this section after the first run. Any later change goes in log.md with its reason, and the frozen result is reported alongside. (extra) = my own choice, not from a source; the values marked (extra) are arbitrary and are reported with sensitivity runs, not tuned.

### Questions
1. Part A: how do simple measures (idea perplexity, semantic distance, length) compare with each other on the reviewer novelty labels? (Paras asked for a comparison of interestingness measures.)
2. Part B: does the learning-based version of compression progress (briefly train the model on the idea, then score later papers with the idea NOT in context) separate low from high novelty on tokens that cannot be explained by copying words from the idea?

### Reused from Experiments 1 and 2 (unchanged)
- Train split only; test.json untouched. Labels: low = 1-2, high = 4-5, 3 dropped.
- Ideas: the same 100 stratified train ideas as the smoke test (25 per low/high x year cell, seed 0).
- E: primary = top-20 ICLR 2024 abstracts by MiniLM (all-MiniLM-L6-v2) cosine after the 0.80 paraphrase threshold; robustness = TF-IDF top-20 with the same threshold. Abstract budget 256 tokens.
- Controls: topic_only and random_short exactly as built in Experiment 1 (same code, same seed).
- Model: EleutherAI/pythia-160m, revision 50f5173d, fp32, GPU allowed (parity verified, max NLL diff 1.15e-4 nats/token).
- Metric: AUROC low vs high with the existing auroc_ci (1,000 bootstrap resamples). Bar: 0.63. With 50 vs 50 ideas a 95% CI is about +/-0.11 (computed from the standard AUROC variance formula), so this run can only see large effects.

### Part A: baseline measures (no E, no fine-tuning)
Computed on all 1,104 train ideas and on the same 100. Report each AUROC with CI. Report the sign as is; never flip it.
- A1 idea perplexity: exp(mean NLL) of BOS + idea_text under pythia-160m (simplified: not conditioned on context as in Bao et al. SI A.12).
- A2 semantic distance: 1 - mean cosine (MiniLM) between the idea and its own related-work abstracts. (Simplified: Bao et al. use MPNet.) Related-work embeddings must be built; they do not exist yet.
- A3 idea length in tokens.
- A4 inverted-U check (AUROC cannot see a middle peak): (a) P(high) by perplexity tercile; (b) 5-fold CV logistic regression on [ppl] vs [ppl, ppl^2], AUROC with CI for both. Same for A2.
- Context: mean top-20 MiniLM similarity to E already gives 0.486 [0.419, 0.554]; idea length gives 0.600 [0.535, 0.661].

### Part B: learning-based compression progress
- Per idea and per condition (real idea, topic_only, random_short): reload the ORIGINAL weights; fresh AdamW (lr 5e-5 (extra), weight decay 0, betas default, seed 0); train on BOS + text, one full-batch step per update on the single sequence; no dropout. Record E scores after k = 1, 2, 4, 8 steps (cumulative).
- V_before = mean per-token NLL on E with prefix BOS + "\n\n" under the original weights (the existing no-idea Run A). V_after_k = the same score under the updated weights, still with NO idea in the prefix. Score_k = V_before - V_after_k, per token, in nats.
- The KV-cache shortcut in score_ideas.py is invalid once weights change; re-run scoring per checkpoint.
- Frozen primary: k = 4 (extra). Primary score = (real - topic_only) at k = 4 on MiniLM E. Robustness: TF-IDF E. k = 1, 2, 8 and the random_short result are reported as sensitivity, never used to pick the primary.
- Model size: 160M only. A full AdamW fine-tune of 1.4B does not fit in 8 GB (estimate, UNVERIFIED); LoRA would be a separate, later decision.

### Non-copied tokens: three nested tiers (stopwords and pure digits excluded from both groups in every tier; same list as report_scores.content_words)
- T0: abstract word (lowercase, [A-Za-z0-9]+) does not occur in the idea word set.
- T1: T0 plus no match after Porter stemming (idea words and abstract words stemmed).
- T2: T1 plus sentence masking: drop every abstract token inside any abstract sentence whose MiniLM cosine to some idea sentence is >= tau_s. Primary tau_s = 0.70 (extra); sensitivity at 0.60 and 0.80.
- Report the primary score at T0, T1, T2(0.60/0.70/0.80), plus gain by token position (first 32, 33-128, 129-256).
- Wording: the claim is "gain on tokens not lexically or semantically near the idea", not "no copying". Tier 2 only bounds leakage.
- Old rule (score_ideas.py lines 166-175: whole-word match, stopwords and digits counted as copied, no stemming) is kept for comparison and called T-old.

### Sanity checks (learning rate / steps may be adjusted ONLY on these, never on AUROC or held-out gains)
- NLL on the training text itself must fall at every k (real idea must fall by at least 10% at k = 4).
- Under random_short the mean E NLL must not rise by more than 0.5 nats/token at k = 8.
- If a check fails: stop, report, do not tune toward the label result.

### Decision rules (written before running)
- FAIL (stop, write up as a negative result at this scale): at T2(0.70) the primary AUROC CI includes 0.5 AND the point estimate is below 0.63 AND the mean (real - topic_only) gain CI includes 0. Read: not supported with a 160M model on reviewer-novelty labels; not ruled out in general (larger models, other labels, other E untested).
- CONTINUE: the T2 primary AUROC CI lower bound is above 0.5. Then scale to 300 ideas with both E's, no setting changes.
- Anything in between: report as inconclusive; do not scale; no setting changes.
- Part A has no pass/fail; it is the comparison table. Read each value against the 0.63 bar and against idea length.

### Secondary analysis: novelty x similarity 2x2 (Sushrut's design, "idea v2")
- Axes: reviewer novelty (low 1-2 vs high 4-5) x similarity (median split, within the analysed ideas, of mean top-20 MiniLM cosine to E). Reviewer novelty is a stand-in for interestingness, the only label available; say so wherever this is reported.
- Outcome: the Part B primary score (real - topic_only, k = 4) at T2(0.70); also report T0.
- Test: interaction contrast (HighNov,HighSim - HighNov,LowSim) - (LowNov,HighSim - LowNov,LowSim), bootstrap 95% CI (1,000 resamples); plus a linear regression score ~ novelty * similarity.
- Read: a similarity main effect only = the score tracks topical closeness. A novelty effect that survives within each similarity half = the score tracks novelty. Interaction = novelty matters only at some similarity levels.
- Also run it on the existing in-context scores (300 ideas, both model sizes), which costs no model runs.
- Power: about 25 ideas per cell at n = 100 (75 at n = 300), so only large interactions are detectable.

### Required reports
Part A table; Part B table by tier and by k; gain by token position; AUROC with CI for each cell; correlation with idea length; fraction of tokens kept at each tier; sanity-check values; runtime; comparison with the in-context non-copied result (1.4B: MiniLM E 0.504 [0.443, 0.571]).

### Limitations
One small model; reviewer labels are noisy; n = 100 detects only large effects; learning rate, k and tau_s are arbitrary; E is selected by similarity, which the topic_only control only partly removes.

### Outcome (added Fri 2026-10-23, after the runs; the frozen sections above are unchanged)
* Part B, full set of 755 low/high train ideas (160m, single-idea fine-tune, lr 1e-5 chosen by the sanity checks, k = 4, MiniLM E, T2@0.70): AUROC low vs high 0.479 [0.437, 0.516]; mean (real - topic_only) gain -0.0320 [-0.0354, -0.0285] nats/token.
* Verdict: "Literal frozen rule: INCONCLUSIVE (the FAIL clause required the gain CI to include 0; the gain is significantly negative, a case the rule did not cover). Substantive reading: no evidence the score separates high from low novelty; the CI rules out meaningful separation."
* Caveat: at k = 4 the gain is negative in every condition (real -0.156, topic_only -0.124, random_short -0.09 nats/token), so the single-idea fine-tune damages prediction rather than producing compression progress. The claim is limited to this operationalisation at 160M.
* Changes made after the freeze, each logged with its reason in log.md (2026-10-22): the Part B sample (all 755 low/high ideas instead of 100), lr 5e-5 -> 1e-5 after the sanity check failed, the full-length-abstract sensitivity run, and the context-number correction. Part A and the in-context T0/T1 recompute are in `results/exp3_partA.txt` and `results/exp3_readonly_stats.txt`.
* Full output: `results/exp3_partB.txt`. All measures side by side: `results/summary_all_experiments.md`.

* POST HOC control, added Thu 2026-10-29 (declared in log.md the same day, before any run): random_full = a length-matched unrelated train idea (755 of 755 exact length match; any other train idea, "different field" not enforceable, RINoBench has no field label), same lr 1e-5, k = 1, 2, 4, 8. At k = 4 (T2@0.70, MiniLM E) the mean gain is real -0.1563 vs random_full -0.0797 nats/token; paired D = gain(real) - gain(random_full) = -0.0766 [-0.0802, -0.0728]. Declared reading: D < 0, real hurts more, in-field text disrupts more than unrelated text; about half (51%) of the damage is generic to any short fine-tune. Same sign in every cell (both E's, T0 and T2@0.70, all k). Secondary: AUROC of (real - random_full) 0.502 [0.459, 0.545]. The Part B verdict above is unchanged. Output: `results/exp3_randomfull.txt`.

## Experiment 4 (v2; to be frozen before any code; freeze commit hash: ______)

Status: PLANNED. Do not edit this section after the first run. Any later change goes in log.md with its reason, and the frozen result is reported alongside. (extra) = my own choice, not from a source.

### What changed from the v1 draft
v1 proposed rerunning Part B on all ideas to add power. Step 0 found that Exp 3 Part B already ran on all 755 low/high train ideas (amended in log.md on 2026-10-22, before any Part B code ran). The v1 premise (n = 100, CI about +/-0.11) was wrong. No new model runs are needed or planned. Exp 4 is now the label check only.

### Record of the Exp 3 result at n = 755 (read from stored files; no re-ruling)
- Primary AUROC (T2@0.70, MiniLM E, k = 4): 0.479 [0.437, 0.516]. The CI excludes the 0.63 bar and includes 0.5.
- Mean (real - topic_only) gain CI: [-0.0354, -0.0285] nats/token. It excludes 0 and is negative.
- Frozen Exp 3 verdict stays INCONCLUSIVE: the FAIL rule required the gain CI to include 0, and nobody wrote a clause for a significantly negative gain. This is the same missing-sign gap logged on 2026-10-23.
- Plain reading, recorded as a post hoc interpretation dated 2026-11-30 (it does not replace the frozen verdict): no separation of low from high novelty at +/-0.04 precision, and fine-tuning on the real idea raises held-out loss more than fine-tuning on a topic_only text does.
- Rule amendment for any future use: add "NEGATIVE GAIN: gain CI entirely below 0. Report as: training on the real idea hurts held-out prediction relative to topic_only." Applies only to experiments frozen after this date.

### Test 2: label check (no model runs; descriptive)
2a. Read what RINoBench reports for its judge baselines and any label-agreement or noise figures. Record numbers with page references. Mark anything not found as not found.
2b. Second-label feasibility: can a citation-based label (later citations or a disruption-style index) be built for these 755 ideas from data already available or freely accessible? Time-box: 1 day (extra). If not feasible, say so and drop 2b. If feasible, freeze the label definition (source, date, what counts as high/low) as a dated amendment BEFORE computing any score against it.
2c. If 2b is feasible, report AUROC with 1,000-resample bootstrap CI against the second label for: the Part B primary score, idea perplexity, length, and mean E-similarity. Reading, fixed in advance:
- Part B CI lower bound > 0.5: signal on the second label. Exploratory (not the primary label); do not claim confirmation.
- Part B CI upper bound < 0.5: reversed on the second label. Report as is, never flip.
- Otherwise: null on both labels.

### Small cleanups from stored files (no GPU)
- AUROC by year cell (2022, 2023) for the Part B primary score (the only new cut).
- Per-idea maximum of the random_short k = 8 all-token NLL rise, if the stored files allow; otherwise state in the write-up that this sanity check was run on 5 ideas plus the pooled masked-token value (+0.40).
- Wording fixes for the write-up: the 0.63 bar is the top of the all-feature trivial-baseline CI (0.592 [0.551, 0.632]); length alone is 0.582 [0.541, 0.624]. random_full is a post hoc control (script exp3_partB_randomfull.py), not part of the Exp 3 freeze. Say so wherever they appear.

### Stop rule
After Test 2, compression progress as operationalized here goes to the write-up as it stands. Axes not tested, to be listed as untested: larger models, other training schemes (LoRA, different lr/k), other E, other labels beyond 2b. New ideas go to a parking-lot file, not into code.

### Limitations
One small model; one training scheme; reviewer labels are noisy; lr, k and tau_s are arbitrary; E is selected by similarity, which topic_only only partly removes; 2b may not be feasible.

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

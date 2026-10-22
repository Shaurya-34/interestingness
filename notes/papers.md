# Paper notes

## <Title> | arXiv: <ID> | Pass: 1 / 2 / 3
- Question:
- What they did:
- What they found:
- What they did NOT test:
- New terms:

---

(from Oct 12-13 drafts; merged unchanged except that the draft's own "# Paper notes" title line is dropped. The template above is kept for new papers.)

Template per paper: Question / What they did / What they found / What they did NOT test / New terms.
(extra) = my own addition. (unverified) = not checked against a source.

---

## Schmidhuber 2008, "Driven by Compression Progress"
arXiv 0812.4360v2. Pass 2 (read key sections, skimmed the rest). The PDF header confirms the ID.

- **Question:** can subjective beauty, novelty, surprise, interestingness, curiosity and creativity be explained by one principle?
- **What they did:** a position paper with no experiments. It defines beauty B as the bits needed to encode data given the observer's current model (Sec. 2.3). It defines interestingness I as the first derivative of beauty, i.e. the steepness of the learning curve (Sec. 2.4, Eq. 1). Formal version: r_int(t+1) = f[C(p(t), h(<=t+1)), C(p(t+1), h(<=t+1))], with f(a, b) = a - b (App. A.5, Eq. 5). Both the old and the new compressor are evaluated on the same data, the history so far (p. 19).
- **What they found / claim:** neither pure noise nor fully predictable data is interesting, because neither allows compression progress (Sec. 2.6). Shannon surprise is the wrong notion. Reward should follow improvement of the predictor, not its error (Sec. 3.1 vs 3.2). A KL-divergence version (prior vs posterior) is the "Bayesian surprise" of Itti and Baldi 2005 (Sec. 3.3).
- **What they did NOT test:** no experiment and no human validation that compression progress tracks what people find interesting. Evaluating compressor progress on the whole history is expensive and left open (Sec. 5).
- **New terms:** compression progress, subjective beauty B, interestingness I, "lazy brain", observer-dependence.
- **Use for us:** the definition only. Interestingness is relative to a specific observer state, so fix and report the model and corpus snapshot. It is also time-dependent: once the field absorbs an idea, it stops being interesting. (extra) That is why E must come from after the idea's date.

---

## Bao et al. 2026, "Contemporary AI lacks the imagination to diverge or negate in science"
arXiv 2606.08251v3 (cs.CY). Pass 1 done. Pass 3 planned for Tue Oct 13.

- **Question:** can LLMs generate research ideas that working scientists rate as novel, feasible and probable, and can automated judges replace those scientists?
- **What they did:** 26 LLMs proposed hypotheses from the context and puzzle of 121,640 non-arXiv preprints (biology, medicine, chemistry, social science). 6,749 authors returned 25,139 rating sets on novelty, feasibility, probability and adoption. They tested automated novelty metrics and judges against these ratings, trained a Qwen3-14B reward model, and analysed 39 million papers plus an agent-based simulation.
- **What they found (main numbers):**
  - Non-reasoning LLMs cluster in a narrow "hivemind"; reasoning models spread out; no model proposes null hypotheses much (Fig. 2).
  - Scientists prefer ideas similar to their own. Adoption is driven by probability (0.31) far more than novelty (0.12) or feasibility (0.13). Seniority lowers adoption but not quality ratings.
  - Pairwise novelty accuracy on a held-out set of 5,000 pairs (Fig. 4c): semantic distance 0.55, perplexity 0.55, entropy 0.54, NLI 0.51, 2-gram 0.49, 3-gram 0.34, GraphEval 0.52, LLM judges 0.30 to 0.43. Their trained reward models reach 0.64 (social) and 0.69 (biology). Human-reviewer agreement from 26,731 OpenReview submissions is 61.0 +/- 0.1%.
  - LLM judges show strong central tendency (r below 0.35 with humans).
  - After ChatGPT's release, the share of all-significant papers rose, and the simulation says suppressing nulls collapses net knowledge.
- **What they did NOT test / caveats:**
  - Their novelty baselines all measure deviation of an idea from its context. None measure change in predictability of a field.
  - The 61% reference comes from OpenReview paper scores, a different task from ranking hypotheses.
  - The ChatGPT-era null-claim drop is a before/after trend, not a causal result. AI use is measured only from titles and abstracts.
  - Reward models see the rater's own hypotheses in the prompt.
- **Reusable pieces:**
  - Baseline implementations: SI A.12 (pp. 48-51).
  - Pairwise protocol: SI A.13 (pp. 51-52): consecutive pairs only, ties dropped, Bradley-Terry with a margin term.
  - Contamination check: SI A.1 (pp. 35-36): 10-gram overlap against a 10B-token Dolma v1.6 sample; a chunk counts as matched if over 50% of its 10-grams are found; 4 of 8,000 paragraphs matched, all false positives.
  - SI Table 1 (p. 73): four 7B models' conditional perplexities correlate 0.84 to 0.94 with each other but not with human novelty.
  - Ext. Fig. 2 (p. 23): rated novelty falls as an idea resembles the rater's own work, so novelty is rater-relative.
  - Released data: aggregated ratings, checkpoints and code are said to be at the project repository (link not verified).
- **New terms:** artificial hivemind, null-hypothesis rate, adoption favorability, Mundlak model, center drift, knowledge extension.

---

## RINoBench: Schopf and Färber, LREC 2026, "Is this Idea Novel?"
arXiv 2603.10303 (read the PDF text) and github.com/TimSchopf/RINoBench (README read; folder pages blocked for my tools). Details in rinobench-data.md.

- **Question:** can LLMs judge the novelty of a research idea against its related work, with a 1-5 score and a justification?
- **What they did:** 1,381 ideas from ICLR 2022/23 papers with reviewer-derived scores, justifications and cited related works, plus nine metrics.
- **What they found:** the best model (GPT-5) reaches macro-F1 17.2, and no model gets class 1 right. Justifications look human-like but scores do not match (Table 3).
- **What they did NOT test:** other fields (ICLR ML only); other aspects of quality. Labels are reviewer opinion.
- **New terms:** gold novelty score, known aspects, novelty aspects.

---

## Zhang & Evans 2025, "Language Model Perplexity Predicts Scientific Surprise and Transformative Impact"
arXiv 2509.05591 (link verified). Abstract only. Pass 0.

- **From the abstract:** over 2 million papers scored by perplexity under 5 open LLMs. Higher perplexity predicts more variable review ratings, longer editorial delays, bimodal outcomes, fewer short-term citations, and more interdisciplinary engagement. The pattern reverses in the humanities.
- **(extra, from the abstract only)** This is the B side in Schmidhuber's terms (surprisal of the text), not progress after learning it. If the full paper confirms this, our measure is a distinct step, but check the method section first.
- TODO: read intro and method. Check what they predict (variance and reception, not mean novelty).

---

## Herrmann et al. 2026
arXiv 2605.14831 (unverified). Not opened. Listed in the reading list as part of the prior-art check.
- TODO: open the abstract, then the intro and method. Check whether it already scores ideas by how they improve a model's prediction of a field.

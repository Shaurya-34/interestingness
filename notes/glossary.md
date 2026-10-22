# Glossary

| Term | My definition | Source | Corrected? |
|------|---------------|--------|------------|

(from Oct 12-13 drafts; merged unchanged except that the draft's own "# Glossary" title line is dropped.)

| Term | My definition | Source | Corrected? |
|---|---|---|---|
| Compression progress | The drop in bits needed to encode the same data after the model improves | Schmidhuber 2008, Sec. 1.2, App. A.5 | |
| Subjective beauty B | Bits needed to encode data given the observer's current model; fewer bits means more beautiful | Schmidhuber 2008, Sec. 2.3 | |
| Interestingness I | Time derivative of B: how fast compressibility is improving, as long as the regularity is not yet absorbed | Schmidhuber 2008, Sec. 2.4, Eq. 1 | |
| Intrinsic reward r_int | f(old compressor's cost, new compressor's cost) on the same history, with f(a, b) = a - b | Schmidhuber 2008, App. A.5, Eq. 5 | |
| Bayesian surprise | KL divergence between a predictor's belief before and after an observation | Schmidhuber 2008, Sec. 3.3 (Itti and Baldi 2005) | |
| Surprisal / perplexity | How improbable a text is under a language model (exp of mean NLL). A property of the text alone, not of learning | Zhang & Evans 2025 (abstract); Bao et al. SI A.12 | |
| Conditional perplexity | Perplexity of the idea given its context and puzzle; Bao et al.'s novelty baseline | Bao et al. SI A.12 | |
| Held-out set E | Titles and abstracts of same-field papers published after the idea's date, excluding the idea's paper and near-paraphrases | Our design, Oct 13 | |
| Matched-length control | A random idea of the same length and structure from another field, scored the same way | Our design, Oct 13 | |
| Pairwise accuracy | Fraction of pairs where the predicted ordering matches the human ordering; ties handling must be stated | Bao et al. SI A.13 | |
| AUROC (low vs high) | Probability that a random high-novelty idea scores above a random low-novelty one; used here with scores 1-2 vs 4-5, dropping 3 | Our design | |
| Kendall's tau-b | Rank correlation that handles ties; suits 5 coarse ordinal classes | Standard | |
| Artificial hivemind | Non-reasoning LLMs generating very similar ideas for the same input | Bao et al., Fig. 2a | |
| Null hypothesis rate | Share of generated hypotheses that state no effect, no relation or no difference | Bao et al., Fig. 2d | |
| Adoption favorability | Rater's willingness to pursue an idea (1-7); driven mostly by probability | Bao et al., Ext. Table 2 | |
| Gold novelty score | RINoBench label: reviewers' technical and empirical novelty scores averaged and binned to 1-5 | RINoBench paper Sec. 4.1.1 | |
| `venueid` | RINoBench field with the ICLR year (2022 or 2023); the only time signal per idea | RINoBench data | |

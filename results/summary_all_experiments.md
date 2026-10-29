# All measures, Experiments 1-3

AUROC for separating low (reviewer novelty 1-2) from high (4-5) ideas on RINoBench train; high is the positive class and the sign is reported as is (above 0.5 = a larger value goes with higher novelty). Intervals are 95% percentile bootstraps over ideas (1,000 resamples, seed 0) and cover sample noise only. **Bar: 0.63** (top of the trivial-feature interval, frozen in plan.md); no point estimate below reaches it. The rows use different idea sets (100, 300 or 755 ideas), so compare within a set. About 270 intervals were examined in Experiment 3 alone and none was corrected for multiplicity. Reviewer novelty is a stand-in for interestingness.

| Experiment | Measure | Ideas | AUROC [95% CI] |
|---|---|---|---|
| 0, leakage test | trivial features, 5-fold CV logistic regression (reference) | 755 | 0.592 [0.551, 0.632] |
| 1, in-context, pythia-160m | frozen primary: real - topic_only, all tokens, MiniLM E | 300 | 0.518 [0.454, 0.587] |
| | same, TF-IDF E | 300 | 0.506 [0.440, 0.574] |
| | non-copied tokens, old rule (T-old), MiniLM E | 300 | 0.515 [0.449, 0.585] |
| | T-old, TF-IDF E | 300 | 0.518 [0.456, 0.587] |
| | non-copied tokens, T0 (stopwords and digits out), MiniLM E | 300 | 0.533 [0.466, 0.607] |
| | T0, TF-IDF E | 300 | 0.532 [0.469, 0.602] |
| 2, in-context, pythia-1.4b | frozen primary (non-copied, T-old), MiniLM E: **KILLED** by the frozen kill criterion | 300 | 0.504 [0.443, 0.571] |
| | T-old, TF-IDF E | 300 | 0.501 [0.434, 0.568] |
| | all tokens, MiniLM E | 300 | 0.503 [0.439, 0.564] |
| | all tokens, TF-IDF E | 300 | 0.503 [0.438, 0.567] |
| | T0, MiniLM E | 300 | 0.502 [0.439, 0.571] |
| | T0, TF-IDF E | 300 | 0.493 [0.429, 0.559] |
| Covariates (Exp. 1) | mean top-20 MiniLM similarity to E | 300 | 0.486 [0.419, 0.554] |
| | idea length in tokens | 300 | 0.600 [0.535, 0.661] |
| 3, Part A (idea only) | A1 idea perplexity (pythia-160m, BOS + idea) | 755 | 0.517 [0.475, 0.557] |
| | A2 semantic distance (1 - mean MiniLM cosine to own related works) | 755 | 0.539 [0.501, 0.581] |
| | A3 idea length in tokens (**best single measure**) | 755 | 0.582 [0.541, 0.624] |
| 3, Part B (learning-based, pythia-160m, k = 4) | primary: real - topic_only, T2@0.70, MiniLM E, **full set** | 755 | 0.479 [0.437, 0.516] |
| | same, 300-idea subset of Experiments 1/2 | 300 | 0.474 [0.407, 0.540] |
| | T2@0.70, TF-IDF E, full set | 755 | 0.476 [0.429, 0.514] |
| | T2@0.70, TF-IDF E, 300-idea subset | 300 | 0.485 [0.419, 0.550] |
| | T2@0.70, MiniLM E, full-length abstracts (no 256-token cut) | 755 | 0.482 [0.440, 0.520] |
| 3, Part B, POST HOC control (random_full) | real - random_full, T2@0.70, MiniLM E, k = 4 | 755 | 0.502 [0.459, 0.545] |

## Part B verdict
Literal frozen rule: INCONCLUSIVE (the FAIL clause required the gain CI to include 0; the gain is significantly negative, a case the rule did not cover). Substantive reading: no evidence the score separates high from low novelty; the CI rules out meaningful separation.

Mean (real - topic_only) gain at k = 4, T2@0.70: -0.0320 [-0.0354, -0.0285] nats/token. At k = 4 the gain is negative in every condition (real -0.156, topic_only -0.124, random_short -0.09), so the single-idea fine-tune damages prediction rather than producing compression progress. The claim is limited to this operationalisation at 160M.

POST HOC control (random_full, a length-matched unrelated train idea; declared before the run): at k = 4, T2@0.70, MiniLM E, mean gain real -0.156 vs random_full -0.080; paired D = gain(real) - gain(random_full) = -0.0766 [-0.0802, -0.0728], so real hurts more (about half the damage is generic to any short fine-tune, the rest is specific to the idea text). The AUROC of (real - random_full) is 0.502 [0.459, 0.545]. The Part B verdict is unchanged. "Unrelated" is any other train idea: RINoBench has no field label.

## Sources
In-context rows: `results/report_n300.txt`, `results/report_pythia1.4b_n300.txt` and `results/exp3_readonly_stats.txt` (T-old and T0). Covariates: `results/report_n300.txt`. Part A: `results/exp3_partA.txt`. Part B: `results/exp3_partB.txt`; random_full control: `results/exp3_randomfull.txt`. Leakage test: `results/leakage_train_ci.csv`. Decisions and caveats: `log.md`; frozen design: `plan.md`.

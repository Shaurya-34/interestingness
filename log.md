# Weekly log

## Week 1 (Oct 12–16, 2026)
- Did: Step 1 leakage test (`src/leakage_test.py`, train only, n=1104; counts match the expected 60/239/349/322/134). Year filter dropped 132 of 27,871 related works (0.47%); no idea lost all its related works. Results in `results/leakage_train.csv`.
- Found: no strong trivial predictor of the label. Best single feature is words in solution_approach (AUROC low vs high 0.58 overall, 0.63 in 2022, 0.55 in 2023). All 9 features together, 5-fold CV logistic regression: AUROC 0.59 overall, 0.63 (2022), 0.55 (2023). Venue year and frac_dropped are ~0.50. Weak but above chance, so the real measure has to beat roughly 0.6 AUROC to say anything. Spearman rho is at most 0.12 overall (24 tests, no multiple-comparison correction).
- Bootstrap 95% CIs (1,000 resamples, seed 0, pooled out-of-fold AUROC, `results/leakage_train_ci.csv`): all 0.592 [0.551, 0.632]; 2022 0.635 [0.567, 0.696]; 2023 0.545 [0.494, 0.600]. The 2023 interval includes 0.5, so the combined trivial model is not distinguishable from chance there. CIs cover sample noise, not refit variance.
- Data hygiene note: test.json was inspected earlier (before the train-only rule) for fields, score counts and related-work years only. Nothing from it was used in modelling.
- Surprised me:
- Next: Step 2 pilot (Pythia, 20 ideas, shuffled and random-idea controls) is blocked on approval to download the model plus torch/transformers.

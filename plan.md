# Plan

## Question
TODO

## Measure definition
TODO

## Data
TODO

## Baselines
TODO

## Controls
TODO

## Kill criterion
TODO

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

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

# interestingness

**Question:** is a novel idea one that makes the rest of its field easier to predict?

**Status:**
- Experiments 1-3 are done: in-context (Pythia-160M and 1.4B; stopped by the frozen kill criterion in [plan.md](plan.md)), idea-only baselines, and a learning-based single-idea fine-tune (160M). All measures side by side: [results/summary_all_experiments.md](results/summary_all_experiments.md).
- All measures are near chance on RINoBench reviewer-novelty labels. Idea length is best at 0.58, below the 0.63 bar; the learning-based Part B is INCONCLUSIVE by the frozen rule, with no evidence of separation (AUROC 0.479 [0.437, 0.516]).
- Next: the write-up. Details, caveats and decisions are in [log.md](log.md).

## The measure
For an idea x and later same-field abstracts E: `score(x)` = mean per-token NLL of E with no idea in the prompt, minus the same with the idea in the prompt, under a fixed language model (Pythia, trained on the Pile). No LLM judge, only token probabilities. Primary score = real idea minus a topic-only control (TF-IDF keywords of the problem statement), so a gain has to beat just naming the topic.

- **Ideas and labels:** RINoBench train split (ICLR 2022/23, 1,104 ideas), reviewer novelty 1-5. Low = 1-2, high = 4-5.
- **Later papers:** 7,404 ICLR 2024 submissions. E = the idea's 20 nearest abstracts (MiniLM, with TF-IDF as a robustness check), after dropping any with cosine >= 0.80 to the idea.
- **Controls:** topic_only, shuffled words, random other idea, random_short. 300 ideas, 150 low and 150 high, fixed seeds.

## Results (AUROC low vs high, bootstrap 95% CI)

| Score | Pythia-160M | Pythia-1.4B |
|---|---|---|
| Primary, all tokens, MiniLM E | 0.518 [0.454, 0.587] | 0.503 [0.439, 0.564] |
| Primary, all tokens, TF-IDF E | 0.506 [0.440, 0.574] | 0.503 [0.438, 0.567] |
| Primary, non-copied tokens, MiniLM E | 0.515 [0.449, 0.585] | 0.504 [0.443, 0.571] |
| Primary, non-copied tokens, TF-IDF E | 0.518 [0.456, 0.587] | 0.501 [0.434, 0.568] |

- **Gain is lexical.** The idea helps almost only on abstract tokens whose word is also in the idea (+0.12 to +0.15 nats/token). On other tokens the real idea is slightly worse than the topic keywords (-0.01 to -0.03).
- **Bar not met.** Frozen bar was ~0.63. Idea length alone gives 0.600 [0.535, 0.661]; mean top-20 similarity gives 0.49 and 0.46.
- **Not established:** that no version of the idea works. This is one model family, one corpus, in-context only, and a noisy label. `test.json` has not been touched.

## Files
- [plan.md](plan.md): frozen choices and kill criterion, committed before scoring. [log.md](log.md): what was run, with caveats.
- `src/`: `leakage_test.py` (trivial-feature baseline), `load_iclr2024.py`, `similarity_report.py`, `score_ideas.py` (scorer), `report_scores.py`, `compare_models.py`, `parity_check.py`.
- `results/`: numeric reports only (`report_*`, `compare_160m_vs_1.4b.*`, `leakage_train*.csv`, parity and run metadata).

## Reproduce
Paths are Windows-specific and hard-coded in `src/`. Data is not in this repo.
1. `python -m venv .venv`, activate, `pip install -r requirements.txt`. A second venv with a CUDA build of torch was used for the 1.4B run.
2. Get RINoBench (`github.com/TimSchopf/RINoBench`) and save the ICLR 2024 submission pages from the OpenReview API by hand (a script gets a bot challenge).
3. Run `load_iclr2024.py`, `similarity_report.py`, `score_ideas.py 75 [--model 1.4b --device cuda --chunk 2]`, then `report_scores.py 75`.

## Data notes
RINoBench: Schopf and Faerber, LREC 2026, used locally and not redistributed. ICLR 2024 abstracts were downloaded from OpenReview, kept local, and are not redistributed here. Raw per-idea scores are not published for the same reason.

# RINoBench data notes

(from Oct 12-13 drafts; copied unchanged. Status of its TODO list is in log.md, 2026-10-22.)

Sources: the paper (arXiv 2603.10303, read directly), the GitHub README (read directly), and your own inspection of the cloned repo on D:\RINoBench (the schema, counts and script summaries below came from that inspection and an analysis of the scripts that I have not seen myself). GitHub folder pages were blocked for my tools.
Licence: no LICENSE file appears in the repo file list (checked in the README page listing). The paper's ethics statement says research and educational use only, not for high-stakes judgments of ideas. The Hugging Face card was not checked by me, so verify its licence field yourself.

## What it is
1,381 research ideas from ICLR 2022 and 2023 submissions, each with a reviewer-derived novelty score (1-5), a gold justification and related works. Split: 1,104 train, 277 test (stratified 80:20). Dataset: huggingface.co/datasets/TimSchopf/RINoBench. Code: github.com/TimSchopf/RINoBench.

## Schema (per record)
- `source`: OpenReview forum URL (unique)
- `venueid`: ICLR.cc/2022/Conference or ICLR.cc/2023/Conference
- `research_idea`: objective, problem_statement, solution_approach (strings)
- `novelty_score`: integer 1-5 (gold label)
- `novelty_reasoning`: gold justification (derived from reviews; never use as input)
- `related_works`: list of {title, abstract, authors, year, venue, url}

## Counts
- Class counts (paper Table 2), train / test / total: 1: 60 / 15 / 75; 2: 239 / 60 / 299; 3: 349 / 87 / 436; 4: 322 / 81 / 403; 5: 134 / 34 / 168.
- Venue year: train 417 (2022) and 687 (2023); test 106 and 171.
- Related works per idea: minimum 5, median about 23-24, mean 25.2, maximum 81 (train) or 74 (test). Totals: 27,871 train, 6,970 test.

## How it was built (paper Sec. 4.1, plus script analysis)
1. Scraped ICLR 2022/23 submissions and reviews: 6,410 papers.
2. Dropped papers where reviewers' novelty scores differ by more than 1 point: 3,535 left.
3. Averaged technical and empirical novelty scores into a continuous `mean_novelty`, then binned to 5 classes. The paper says "binned into five intervals"; `redo_binning.py` (per script analysis, unverified by me) uses a 70% quantile / 30% equal-width blend. The continuous score is not in the released files.
4. Ideas written by GPT-OSS-120B from title, abstract and reviewer summaries, as three fields.
5. Related works: references cited in the paper's introduction and related-work sections (OCR via Nougat, lookup via Semantic Scholar). Ideas with fewer than 5 were dropped. Per the script analysis, only references with an abstract are kept.
6. Gold justification: an LLM synthesised the reviewers' arguments.
7. Quality filter (LLM judge): idea formally correct; every argument in the justification grounded in the idea or in the retrieved abstracts. Only passing examples are kept: 1,381.

## Problems and caveats
- No continuous score and no per-idea year (only `venueid`). Evaluate per year and with ordinal metrics.
- Related works are per-paper citations, not a field corpus. They overlap with the idea by construction (the authors chose them). About 0.5% are dated after the venue year (119 train ideas, 28 test ideas), probably wrong Semantic Scholar matches, because `verify_paper_match` is commented out in the pipeline (per script analysis). Filter on year greater than venue year.
- Possible reviewer-framing leakage into the idea text (it was written from reviewer summaries).
- (extra, my inference) Survivorship: the quality filter keeps only examples whose novelty can be argued from the idea and cited abstracts.
- ICLR ML only (the authors' own limitation).
- Scripts: `get_related_works.py` has a hard-coded Semantic Scholar API key belonging to the repo author. Do not reuse it; request your own.

## Metrics in the repo
- Score metrics: macro-F1, per-class F1, MAE. Trivial to compute yourself.
- Justification metrics (7): alignment (G-Eval), known- and novelty-aspect recall, additional ratio, hallucination rate. These need GPT-4.1 and API keys; not relevant to a scalar measure.
- Paper's best result: GPT-5 macro-F1 17.2; no model scores above 0 on class 1.

## TODO
- Leakage test: does `novelty_score` track `venueid`, number of related works, or idea length?
- Check the correlation of our measure with idea length.
- Decide the source of the held-out set E (ICLR 2024 and 2025 titles and abstracts?).
- Confirm the Hugging Face licence field.

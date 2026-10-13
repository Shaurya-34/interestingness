"""Print random idea / 2024-abstract pairs per MiniLM cosine band, to choose the paraphrase threshold by eye.

Uses the saved embeddings from similarity_report.py. Pools every (idea, abstract) pair in the
1,104 x 7,404 matrix, not just top-20 pairs, since the threshold applies to all of them. Train only.
"""
import json
import random
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TRAIN = Path(r"D:\RINoBench\data\final_benchmark_dataset\train.json")  # test.json is never opened
BANDS = [(0.70, 0.75), (0.75, 0.80), (0.80, 0.85), (0.85, 0.90), (0.90, 1.01)]
PER_BAND, SEED = 5, 0
SHORT = {"ICLR.cc/2024/Conference": "accepted", "ICLR.cc/2024/Conference/Rejected_Submission": "rejected",
         "ICLR.cc/2024/Conference/Withdrawn_Submission": "withdrawn",
         "ICLR.cc/2024/Conference/Desk_Rejected_Submission": "desk_rejected"}


def first_sentences(text, n=2):
    """First n sentences; split on ., ! or ? followed by whitespace (abbreviations like 'e.g.' can split early)."""
    return " ".join(re.split(r"(?<=[.!?])\s+", " ".join(text.split()))[:n])


def main():
    ideas = json.loads(TRAIN.read_text(encoding="utf-8"))
    subs = json.loads((ROOT / "data" / "iclr2024_submissions.json").read_text(encoding="utf-8"))
    S = np.load(ROOT / "data" / "emb_train_ideas.npy") @ np.load(ROOT / "data" / "emb_iclr2024_abstracts.npy").T
    rng = random.Random(SEED)
    out = []
    for lo, hi in BANDS:
        ii, jj = np.where((S >= lo) & (S < hi))
        label = f"{lo:.2f}-{hi:.2f}" if hi <= 1 else f"{lo:.2f}+"
        out.append(f"\n{'=' * 100}\nBAND {label}: {len(ii)} pairs over {len(set(ii))} ideas "
                   f"(showing {min(PER_BAND, len(ii))} random)\n{'=' * 100}")
        for n in rng.sample(range(len(ii)), min(PER_BAND, len(ii))):
            i, j = ii[n], jj[n]
            out.append(f"\ncos={S[i, j]:.3f}  idea {i} ({ideas[i]['venueid'].split('/')[1]}, "
                       f"{ideas[i]['source'].split('=')[-1]})  vs 2024 [{SHORT.get(subs[j]['venueid'], 'other')}]"
                       f"\n  IDEA problem statement: {ideas[i]['research_idea']['problem_statement']}"
                       f"\n  2024 title: {subs[j]['title']}"
                       f"\n  2024 abstract (first 2 sentences): {first_sentences(subs[j]['abstract'])}")
    text = "\n".join(out)
    print(text)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "threshold_pairs.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

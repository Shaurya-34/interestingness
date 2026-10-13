"""Step 2 pilot: two-pass compression-progress scorer. Debugging only, NOT evidence.

Stand-in evaluation text = abstracts of the idea's own (year-filtered) related works. These predate the
idea and overlap with it, so scores are inflated and say nothing about the hypothesis.

score(idea) = mean over abstracts of [ mean NLL(abstract | no idea) - mean NLL(abstract | prefix) ],
loss counted on abstract tokens only. Prefix conditions, all cut to the same token length L:
  real     - the idea text (objective + problem + approach)
  shuffled - the same idea's words in random order
  random   - another record's idea text
Train split only. novelty_score is used only to pick which ideas to score, never as model input.
"""
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from transformers import AutoModelForCausalLM, AutoTokenizer

TRAIN = Path(r"D:\RINoBench\data\final_benchmark_dataset\train.json")  # test.json is never opened
MODEL = (r"D:\interestingness\hf_cache\models--EleutherAI--pythia-160m\snapshots"
         r"\50f5173d932e8e61f858120bcb800b97af589f46")
OUT = Path(__file__).resolve().parent.parent / "results"
SEED = 0
PER_CELL = 5          # ideas per (low/high) x (venue year) cell -> 20 ideas
N_ABSTRACTS = 10
PREFIX_BUDGET = 256   # max idea tokens
ABSTRACT_BUDGET = 256  # max abstract tokens
CONDITIONS = ["real", "shuffled", "random"]


def idea_text(r):
    i = r["research_idea"]
    return " ".join([i["objective"], i["problem_statement"], i["solution_approach"]])


def usable_abstracts(r):
    vy = int(r["venueid"].split("/")[1])
    return [w["abstract"] for w in r["related_works"] if w["year"] <= vy and w.get("abstract")]


def pick_ideas(data, rng):
    chosen = []
    for group, scores in [("low", (1, 2)), ("high", (4, 5))]:
        for vy in (2022, 2023):
            pool = [k for k, r in enumerate(data) if r["novelty_score"] in scores
                    and int(r["venueid"].split("/")[1]) == vy and len(usable_abstracts(r)) >= 5]
            chosen += [(k, group) for k in rng.sample(pool, PER_CELL)]
    return chosen


@torch.inference_mode()
def mean_nll(model, prefix_ids, abstract_ids):
    """Mean per-token NLL of abstract_ids given prefix_ids; prefix tokens are not in the loss."""
    ids = torch.tensor([prefix_ids + abstract_ids])
    logits = model(ids).logits[0, :-1]
    targets = ids[0, 1:]
    nll = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    return nll[len(prefix_ids) - 1:].mean().item()  # only abstract positions


def main():
    t0 = time.time()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)

    data = json.loads(TRAIN.read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, torch_dtype=torch.float32).eval()
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    bos, sep = [tok.eos_token_id], enc("\n\n")  # Pythia has no BOS token; <|endoftext|> plays that role
    print(f"model: pythia-160m, {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M params, "
          f"torch {torch.__version__}, threads {torch.get_num_threads()}")

    rows = []
    for n, (k, group) in enumerate(pick_ideas(data, rng), 1):
        r = data[k]
        real_full = enc(idea_text(r))
        words = idea_text(r).split()
        rng.shuffle(words)
        shuf_full = enc(" ".join(words))
        L = min(len(real_full), len(shuf_full), PREFIX_BUDGET)
        # random control: another record's idea with at least L tokens, cut to L
        while True:
            j = rng.randrange(len(data))
            other = enc(idea_text(data[j]))
            if j != k and len(other) >= L:
                break
        prefixes = {"real": real_full[:L], "shuffled": shuf_full[:L], "random": other[:L]}

        abstracts = rng.sample(usable_abstracts(r), min(N_ABSTRACTS, len(usable_abstracts(r))))
        per_cond = {c: [] for c in CONDITIONS}
        for a in abstracts:
            a_ids = enc(a)[:ABSTRACT_BUDGET]
            base = mean_nll(model, bos + sep, a_ids)  # condition A: nothing but BOS + separator
            for c in CONDITIONS:
                per_cond[c].append(base - mean_nll(model, bos + prefixes[c] + sep, a_ids))
        row = {"source": r["source"], "group": group, "venue_year": int(r["venueid"].split("/")[1]),
               "idea_tokens_full": len(real_full), "prefix_len_L": L, "n_abstracts": len(abstracts)}
        row.update({f"score_{c}": float(np.mean(per_cond[c])) for c in CONDITIONS})
        rows.append(row)
        print(f"[{n:2d}/20] {group:4s} {row['venue_year']} L={L:3d} "
              + " ".join(f"{c}={row[f'score_{c}']:+.3f}" for c in CONDITIONS), flush=True)

    runtime = time.time() - t0
    OUT.mkdir(exist_ok=True)
    with open(OUT / "pilot_scores.json", "w") as f:
        json.dump(rows, f, indent=2)

    summary = {"runtime_seconds": runtime, "n_ideas": len(rows), "mean_score": {}, "real_beats": {},
               "spearman_with_idea_tokens": {}}
    print("\nmean score (nats/token; positive = prefix helped)")
    for g in ("low", "high"):
        sub = [x for x in rows if x["group"] == g]
        summary["mean_score"][g] = {c: float(np.mean([x[f"score_{c}"] for x in sub])) for c in CONDITIONS}
        print(f"  {g:4s} n={len(sub)} " + " ".join(f"{c}={summary['mean_score'][g][c]:+.3f}" for c in CONDITIONS))
    for c in ("shuffled", "random"):
        wins = np.array([x["score_real"] > x[f"score_{c}"] for x in rows])
        diff = np.array([x["score_real"] - x[f"score_{c}"] for x in rows])
        summary["real_beats"][c] = {"fraction": float(wins.mean()), "mean_paired_diff": float(diff.mean())}
        print(f"real > {c}: {wins.sum()}/{len(rows)} ({wins.mean():.0%}), mean paired diff {diff.mean():+.4f}")
    length = [x["idea_tokens_full"] for x in rows]
    for c in CONDITIONS:
        rho, p = spearmanr(length, [x[f"score_{c}"] for x in rows])
        summary["spearman_with_idea_tokens"][c] = {"rho": float(rho), "p": float(p)}
        print(f"spearman(score_{c}, idea tokens) rho={rho:+.3f} p={p:.3f}")
    print(f"runtime: {runtime:.0f}s on CPU")
    with open(OUT / "pilot_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()

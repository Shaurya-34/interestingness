"""Experiment 4 cleanups from stored files (no GPU, no model run; exp4_spec.md "Small cleanups").

(1) AUROC low vs high by year cell (2022, 2023) for the Part B primary score (real - topic_only, T2@0.70, k = 4, MiniLM E), using the
    same masks as exp3_partB_randomfull_analysis.py (itself cross-checked against exp3_partB.txt); the pooled value is printed as a check.
(2) Per-idea random_short k = 8 all-token NLL rise: token-weighted mean over the idea's E abstracts (both E sets, as in the sanity check)
    of (NLL after 8 steps - NLL before), over every stored token (first 256 tokens of each abstract, no tier mask).
Usage (CPU venv): python exp4_cleanups.py        writes results/exp4_cleanups.txt
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp3_partB_analysis as A  # noqa: E402
import exp3_partB_randomfull_analysis as R  # noqa: E402
from exp3_partB import E_FILE, ROOT, TRAIN, read_idea  # noqa: E402

lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def main():
    ideas = json.loads(TRAIN.read_text(encoding="utf-8"))  # train split only
    subs = json.loads((ROOT / "data" / "iclr2024_submissions.json").read_text(encoding="utf-8"))
    E = json.loads(E_FILE.read_text(encoding="utf-8"))
    ids = json.loads((R.DIR_B / "manifest.json").read_text(encoding="utf-8"))["idea_ids"]
    need = {x for i in ids for x in E[str(i)]["E_minilm"] + E[str(i)]["E_tfidf"]}
    a_spans, a_emb, i_emb = A.sentence_embeddings(ideas, subs, sorted(need), ids)

    prim = np.array([R.process(i, ideas, subs, E, a_spans, a_emb, i_emb, "random_short")[0][("minilm", "T2@0.70", 4)][:2] for i in ids])
    score = prim[:, 0] - prim[:, 1]  # real - topic_only = V_topic - V_real
    y = np.array([ideas[i]["novelty_score"] >= 4 for i in ids])
    year = np.array([ideas[i]["venueid"].split("/")[1] for i in ids])
    say("Experiment 4 cleanups (stored files only). Primary score = real - topic_only, T2@0.70, k=4, MiniLM E; AUROC low vs high, "
        "high positive, sign as is, 1,000-resample bootstrap.")
    say(f"pooled (check against exp3_partB.txt, 0.479 [0.437, 0.516]): n={len(ids)} AUROC {A.fmt(A.auc(y, score))}")
    for yr in ("2022", "2023"):
        m = year == yr
        say(f"  {yr}: n={int(m.sum())} (low {int((~y[m]).sum())}, high {int(y[m].sum())}) AUROC {A.fmt(A.auc(y[m], score[m]))}; "
            f"mean primary gain {A.fm(A.mean_ci(score[m]))}")
    say(f"Intervals examined (no multiplicity correction): {A.N_INTERVALS['n']}.")

    rises = []
    for i in ids:
        _, absts = read_idea(R.DIR_B / f"{i:04d}.jsonl.gz")
        w = np.array([len(d["base"]) for d in absts])
        m = np.array([float((d["nll"]["random_short"][8] - d["base"]).mean()) for d in absts])
        rises.append(float(np.average(m, weights=w)))
    rises = np.array(rises)
    q = np.percentile(rises, [0, 5, 50, 95, 100])
    say("\nrandom_short k=8 all-token E-NLL change (after - before, positive = worse; sanity limit +0.5 nats/token), per idea, all 755 ideas:")
    say(f"  mean {rises.mean():+.3f}; min {q[0]:+.3f}, p5 {q[1]:+.3f}, median {q[2]:+.3f}, p95 {q[3]:+.3f}, max {q[4]:+.3f}; "
        f"ideas above +0.5: {int((rises > 0.5).sum())} of {len(rises)}; above +0.4: {int((rises > 0.4).sum())}")
    (ROOT / "results" / "exp4_cleanups.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Side-by-side of pythia-160m (CPU) vs pythia-1.4b (GPU) on the same 300 train ideas.

Reads two scored-ideas files written by score_ideas.py. Same definitions as report_scores.py: score = mean over an
idea's E abstracts; AUROC low (1-2) vs high (4-5) with a 1,000-resample bootstrap 95% CI.
Usage: python compare_models.py SCORES_160M SCORES_1_4B
"""
import json
import sys
from pathlib import Path

import numpy as np

from report_scores import auroc_ci, fmt, idea_scores, nc_scores

ROOT = Path(__file__).resolve().parent.parent
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def copied_scores(rec, which):
    """real - topic_only per token over copied tokens (word in idea), mean over the idea's E abstracts."""
    vals = []
    for a in rec[f"E_{which}"]:
        t = rec["tok_nll"][str(a)]
        m = np.array(t["copied"]) == 1
        if m.any():
            vals.append(np.mean((np.array(t["topic_only"]) - np.array(t["real"]))[m]))
    return float(np.mean(vals))


def load(path, ideas_order):
    recs = {r["idx"]: r for r in map(json.loads, Path(path).read_text(encoding="utf-8").splitlines())}
    return [recs[i] for i in ideas_order]


def main(path_a, path_b):
    a_all = [json.loads(l) for l in Path(path_a).read_text(encoding="utf-8").splitlines()]
    idx = sorted(r["idx"] for r in a_all if r["rank"] < 75)
    A, B = load(path_a, idx), load(path_b, idx)
    y = np.array([r["label"] >= 4 for r in A])
    say(f"{len(idx)} ideas ({int((~y).sum())} low / {int(y.sum())} high), same ideas, E, conditions, threshold, seeds")
    same_E = all(a["E_minilm"] == b["E_minilm"] and a["E_tfidf"] == b["E_tfidf"] for a, b in zip(A, B))
    say(f"E identical across the two files: {same_E}")
    out = {}
    for which, name in (("minilm", "MiniLM top-20 (primary E)"), ("tfidf", "TF-IDF top-20 (robustness E)")):
        say(f"\n=== E = {name} ===")
        say(f"{'score':34}{'160m low':>9}{'160m high':>10}{'160m AUROC [CI]':>24}   "
            f"{'1.4b low':>9}{'1.4b high':>10}{'1.4b AUROC [CI]':>24}")
        rows = {
            "real (saving vs no idea)": lambda r: idea_scores(r, which)["real"],
            "topic_only (saving)": lambda r: idea_scores(r, which)["topic_only"],
            "shuffled (saving)": lambda r: idea_scores(r, which)["shuffled"],
            "random (saving)": lambda r: idea_scores(r, which)["random"],
            "random_short (saving)": lambda r: idea_scores(r, which)["random_short"],
            "primary, all tokens (real-topic)": lambda r: idea_scores(r, which)["primary"],
            "PRIMARY non-copied tokens": lambda r: nc_scores(r, which),
            "copied tokens (real-topic)": lambda r: copied_scores(r, which),
        }
        for label, fn in rows.items():
            cells = []
            for recs in (A, B):
                v = np.array([fn(r) for r in recs])
                ci = auroc_ci(y, v)
                cells.append((v[~y].mean(), v[y].mean(), ci))
                out.setdefault(which, {}).setdefault(label, []).append(
                    {"low": float(v[~y].mean()), "high": float(v[y].mean()), "auroc_ci": list(map(float, ci))})
            (l1, h1, c1), (l2, h2, c2) = cells
            say(f"{label:34}{l1:+9.4f}{h1:+10.4f}{fmt(c1):>24}   {l2:+9.4f}{h2:+10.4f}{fmt(c2):>24}")
    for tag, recs in (("160m", A), ("1.4b", B)):
        secs = sum(r["seconds"] for r in recs)
        say(f"\nruntime {tag}: {secs / 60:.1f} min for {len(recs)} ideas ({secs / len(recs):.1f} s/idea)")
    (ROOT / "results" / "compare_160m_vs_1.4b.txt").write_text("\n".join(lines), encoding="utf-8")
    (ROOT / "results" / "compare_160m_vs_1.4b.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    say("\nwrote results/compare_160m_vs_1.4b.txt and .json")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

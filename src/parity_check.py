"""Compare two scored-ideas files on their shared ideas: max abs difference in per-abstract NLL and token NLL.

Usage: python parity_check.py REFERENCE.jsonl CANDIDATE.jsonl
Per-token values are stored rounded to 4 decimals, so token differences below ~1e-4 are rounding.
"""
import json
import sys
from pathlib import Path

import numpy as np


def load(p):
    return {r["idx"]: r for r in map(json.loads, Path(p).read_text(encoding="utf-8").splitlines())}


ref, cand = load(sys.argv[1]), load(sys.argv[2])
shared = sorted(set(ref) & set(cand))
mean_diff, tok_diff, worst = [], [], ("", 0.0)
same_E = same_flags = same_tok_len = True
for i in shared:
    a, b = ref[i], cand[i]
    same_E &= a["E_minilm"] == b["E_minilm"] and a["E_tfidf"] == b["E_tfidf"]
    same_tok_len &= a["tok_len"] == b["tok_len"]
    for k, d in a["nll"].items():
        for c, v in d.items():
            diff = abs(v - b["nll"][k][c])
            mean_diff.append(diff)
            if diff > worst[1]:
                worst = (f"idea {i} abstract {k} {c}", diff)
        for c in ("real", "topic_only"):
            tok_diff.append(np.max(np.abs(np.array(a["tok_nll"][k][c]) - np.array(b["tok_nll"][k][c]))))
        same_flags &= a["tok_nll"][k]["copied"] == b["tok_nll"][k]["copied"]
print(f"{len(shared)} shared ideas, {len(mean_diff)} per-abstract NLL values")
print(f"E sets identical: {same_E}; prefix token lengths identical: {same_tok_len}; copied flags identical: {same_flags}")
print(f"max |diff| per-abstract mean NLL: {max(mean_diff):.2e} nats/token (mean {np.mean(mean_diff):.2e}); worst: {worst[0]}")
print(f"max |diff| token-level NLL: {max(tok_diff):.2e} nats")

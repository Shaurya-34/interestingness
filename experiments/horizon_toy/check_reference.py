"""Step 1 check: compare mean-over-seeds held-out accuracy and participation ratio with the reference in the brief.

Reference (L=6): held-out accuracy 0.02 / 0.83 / 0.99 / 1.00 and PR 2.02 / 1.22 / 1.03 / 1.01 at A = 1 / 3 / 5 / 8;
L=2: held-out accuracy 0.00 at every A. The brief gives no numeric R2 reference, so R2 is printed but not checked.
A difference above TOL is reported as a disagreement; nothing is adjusted.
Usage: python check_reference.py results/main.jsonl
"""
import collections
import json
import sys

import numpy as np

TOL = 0.1
REF_L6 = {1: (0.02, 2.02), 3: (0.83, 1.22), 5: (0.99, 1.03), 8: (1.00, 1.01)}  # A -> (ho_acc, PR)

rows = [json.loads(l) for l in open(sys.argv[1])]
g = collections.defaultdict(list)
for r in rows:
    g[(r["L"], r["A"])].append(r)
mean = lambda L, A, k: float(np.mean([r[k] for r in g[(L, A)]]))

print(f"{len(rows)} rows, {len(g)} cells, seeds per cell: {sorted({len(v) for v in g.values()})}")
print(f"{'L':>2} {'A':>3} {'metric':>7} {'ours':>7} {'ref':>6} {'diff':>7}  flag")
bad = []
for A, (ho_ref, pr_ref) in REF_L6.items():
    for name, key, ref in (("ho_acc", "ho_acc", ho_ref), ("PR", "PR", pr_ref)):
        ours = mean(6, A, key)
        flag = abs(ours - ref) > TOL
        bad += [(6, A, name)] if flag else []
        print(f"{6:>2} {A:>3} {name:>7} {ours:7.3f} {ref:6.2f} {ours - ref:+7.3f}  {'DISAGREES' if flag else 'ok'}")
for A in sorted({a for (L, a) in g if L == 2}):
    ours = mean(2, A, "ho_acc")
    flag = abs(ours - 0.0) > TOL
    bad += [(2, A, "ho_acc")] if flag else []
    print(f"{2:>2} {A:>3} {'ho_acc':>7} {ours:7.3f} {0.0:6.2f} {ours - 0.0:+7.3f}  {'DISAGREES' if flag else 'ok'}")
print("R2(PC1), L=6, no reference given: " + ", ".join(f"A={A}: {mean(6, A, 'R2_pc1'):.3f}" for A in sorted({a for (L, a) in g if L == 6})))
print(f"cells off by more than {TOL}: {bad if bad else 'none'}")

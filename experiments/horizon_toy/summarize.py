import json, sys, collections
import numpy as np
from scipy.stats import spearmanr


def load(p):
    return [json.loads(l) for l in open(p)]


def table(rows, title):
    print(f"\n== {title} ==")
    print(f"{'L':>2} {'A':>3} {'A/S':>5} {'ntr':>4} {'nho':>4} {'trainAcc':>8} {'hoAcc':>11} {'R2(PC1)':>12} {'PR':>11} {'hoMAE':>6} {'CPm_train':>10} {'CPm_ho':>11}")
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["L"], r["A"])].append(r)
    for (L, A), rs in sorted(g.items()):
        f = lambda k: (np.mean([r[k] for r in rs]), np.std([r[k] for r in rs]))
        S = rs[0]["S"]
        print(f"{L:>2} {A:>3} {A/S:>5.2f} {int(np.mean([r['n_train'] for r in rs])):>4} {int(np.mean([r['n_heldout'] for r in rs])):>4} "
              f"{min(r['train_acc'] for r in rs):>8.3f} "
              f"{f('ho_acc')[0]:>6.2f}±{f('ho_acc')[1]:.2f} {f('R2_pc1')[0]:>7.2f}±{f('R2_pc1')[1]:.2f} "
              f"{f('PR')[0]:>6.2f}±{f('PR')[1]:.2f} {f('ho_mae')[0]:>6.1f} {f('CPm_train')[0]:>10.2f} {f('CPm_heldout')[0]:>6.2f}±{f('CPm_heldout')[1]:.2f}")


def corr(rows, title):
    print(f"\n-- Spearman across runs: {title} (n={len(rows)}) --")
    R2 = [r["R2_pc1"] for r in rows]
    for k in ["ho_acc", "ho_mae", "PR", "CPm_heldout", "CPm_train", "CP_train"]:
        v = [r[k] for r in rows]
        rho = spearmanr(R2, v).correlation
        print(f"  R2(PC1) vs {k:<12}: rho={rho:+.2f}" if rho == rho else f"  R2(PC1) vs {k:<12}: undefined (constant)")


for name in sys.argv[1:]:
    rows = load(name)
    table(rows, name)
    deep = [r for r in rows if r["L"] == max(x["L"] for x in rows)]
    corr(deep, f"{name}, deepest net")

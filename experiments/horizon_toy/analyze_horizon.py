"""Tables and plots for Step 2 of the horizon toy (all criteria are pre-declared in log.md, Week 2, 2026-10-19).

  python analyze_horizon.py sgd LR           2a: chosen-lr SGD (results/sgd_lr{LR}.jsonl) vs Adam (results/main.jsonl)
  python analyze_horizon.py fixedn           2b: held-out accuracy vs N (results/fixedn_N*.jsonl) + PNG
  python analyze_horizon.py envsize [FILE LABEL]   2c: S=60 (results/S60.jsonl or FILE) vs S=30 (results/main.jsonl)
  python analyze_horizon.py posthoc_sgd LR   POST HOC: SGD at fixed N vs Adam at the same N and seeds
Held-out accuracy is undefined (NaN) when no held-out pair survives the "seen in training" filter; those seeds are
excluded from means and counted.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent / "results"
OVERLAP_DIFF, OVERLAP_SE = 0.05, 2.0  # pre-declared thresholds for reading (b) and for "flips" in reading (a)


def load(pattern):
    rows = []
    for f in sorted(glob.glob(str(R / pattern))):
        rows += [json.loads(l) for l in open(f)]
    return rows


def stats(rows, key="ho_acc"):
    v = np.array([r[key] for r in rows], float)
    ok = v[~np.isnan(v)]
    se = ok.std(ddof=1) / np.sqrt(len(ok)) if len(ok) > 1 else float("nan")
    return (ok.mean() if len(ok) else float("nan")), se, len(ok), int(np.isnan(v).sum())


def verdict_pairs(means):
    """means: {A: (mean, se)}. Returns per-pair labels and the overall label for one N."""
    As, labels = sorted(means), []
    for i, a in enumerate(As):
        for b in As[i + 1:]:
            d = means[b][0] - means[a][0]
            se = np.hypot(means[a][1], means[b][1])
            tag = "larger A better" if d >= OVERLAP_DIFF and d >= OVERLAP_SE * se else \
                  "smaller A better" if d <= -OVERLAP_DIFF and d <= -OVERLAP_SE * se else "overlap"
            labels.append((a, b, d, se, tag))
    tags = {t for *_, t in labels}
    overall = "OVERLAP" if tags == {"overlap"} else "LARGER A BETTER" if tags <= {"overlap", "larger A better"} else "MIXED"
    return labels, overall


def cmd_sgd(lr):
    adam = [r for r in load("main.jsonl") if r["L"] == 6]
    sgd = load(f"sgd_lr{lr}.jsonl")
    print(f"2a: SGD lr={lr} (chosen from train metrics only) vs Adam, L=6, S=30")
    print(f"{'A':>3} {'ntr':>4} | {'Adam ho_acc (seeds 0-2)':>24} {'(seeds 0-4)':>12} | {'SGD ho_acc':>14} {'SGD PR':>7} {'SGD R2':>7} {'epochs':>7} {'train acc':>9}")
    for A in sorted({r["A"] for r in sgd}):
        a3 = [r for r in adam if r["A"] == A and r["seed"] < 3]
        a5 = [r for r in adam if r["A"] == A]
        s = [r for r in sgd if r["A"] == A]
        m3, e3, *_ = stats(a3)
        m5, e5, *_ = stats(a5)
        ms, es, *_ = stats(s)
        print(f"{A:>3} {int(np.mean([r['n_train'] for r in s])):>4} | {m3:>14.2f}±{e3:<8.2f} {m5:>8.2f}±{e5:.2f} | "
              f"{ms:>8.2f}±{es:<5.2f} {np.mean([r['PR'] for r in s]):>7.2f} {np.mean([r['R2_pc1'] for r in s]):>7.2f} "
              f"{np.mean([r['epochs_used'] for r in s]):>7.0f} {min(r['train_acc'] for r in s):>9.3f}")
    print("(± = standard error over seeds)")


def table_fixedn(rows, label):
    Ns = sorted({r["fixed_n"] for r in rows})
    As = sorted({r["A"] for r in rows})
    print(f"\n{label}: mean held-out accuracy ± SE (seeds used; NaN-dropped) ; rows A, columns N")
    print(f"{'A':>3} " + "".join(f"{'N=' + str(n):>20}" for n in Ns))
    cells = {}
    for A in As:
        line = f"{A:>3} "
        for n in Ns:
            rs = [r for r in rows if r["A"] == A and r["fixed_n"] == n]
            if not rs:
                line += f"{'(skipped)':>20}"
                continue
            m, se, k, nan = stats(rs)
            cells[(A, n)] = (m, se, k, nan, float(np.mean([r["n_heldout"] for r in rs])))
            line += f"{m:>9.3f}±{se:<5.3f} ({k}{'+' + str(nan) + 'nan' if nan else ''})".rjust(20)
        print(line)
    print("mean number of held-out pairs after the 'seen in training' filter:")
    for A in As:
        print(f"{A:>3} " + "".join(f"{cells[(A, n)][4]:>20.1f}" if (A, n) in cells else f"{'-':>20}" for n in Ns))
    return Ns, As, cells


def cmd_fixedn():
    rows = load("fixedn_N*.jsonl")
    Ns, As, cells = table_fixedn(rows, "2b (Adam, L=6, S=30)")
    print("\nPre-declared reading, per N (overlap if every pairwise difference is < 0.05 or < 2 SE; "
          "larger A better if >= 0.05 and >= 2 SE):")
    for n in Ns:
        means = {A: cells[(A, n)][:2] for A in As if (A, n) in cells}
        labels, overall = verdict_pairs(means)
        print(f"  N={n}: {overall}")
        for a, b, d, se, tag in labels:
            print(f"     A={b} minus A={a}: {d:+.3f} (SE {se:.3f}) -> {tag}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for A in As:
        pts = [(n, *cells[(A, n)][:2]) for n in Ns if (A, n) in cells]
        ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts], marker="o", capsize=3, label=f"A={A}")
    ax.set_xlabel("training rows N")
    ax.set_ylabel("held-out accuracy (mean ± SE, 10 seeds)")
    ax.set_title("Horizon vs data quantity (L=6, S=30, Adam)")
    ax.set_xticks(Ns)
    ax.legend()
    fig.tight_layout()
    fig.savefig(R / "fixedn_heldout_vs_N.png", dpi=130)
    print(f"\nwrote {R / 'fixedn_heldout_vs_N.png'}")


def cmd_envsize(s60file="S60.jsonl", label=""):
    s60 = load(s60file)
    s30 = [r for r in load("main.jsonl") if r["L"] == 6]
    out = {}
    for S, rows in ((30, s30), (60, s60)):
        As = sorted({r["A"] for r in rows})
        print(f"\nS={S}{label}, L=6: mean held-out accuracy by A (mean±SE over {len({r['seed'] for r in rows})} seeds)")
        print(f"{'A':>3} {'A/S':>6} {'ntr':>5} {'nho':>4} {'train acc min':>14} {'ho_acc':>12} {'PR':>6} {'R2':>6}")
        means = {}
        for A in As:
            rs = [r for r in rows if r["A"] == A]
            m, se, k, nan = stats(rs)
            means[A] = m
            print(f"{A:>3} {A / S:>6.3f} {int(np.mean([r['n_train'] for r in rs])):>5} {int(np.mean([r['n_heldout'] for r in rs])):>4} "
                  f"{min(r['train_acc'] for r in rs):>14.3f} {m:>7.2f}±{se:<4.2f} {np.mean([r['PR'] for r in rs]):>6.2f} "
                  f"{np.mean([r['R2_pc1'] for r in rs]):>6.2f}")
        above = [A for A in As if means[A] >= 0.9]
        if above:
            hit = min(above)
            below = [A for A in As if A < hit]
            lo = max(below) if below else None
            out[S] = (lo, hit)
            print(f"smallest A with mean held-out accuracy >= 0.9: A={hit}, A/S={hit / S:.3f}; "
                  f"bracket (last A below, first A at/above) = ({lo}, {hit}) -> A/S in ({'-' if lo is None else f'{lo / S:.3f}'}, {hit / S:.3f}]")
        else:
            out[S] = None
            print("no A reaches mean held-out accuracy >= 0.9")
    if out.get(30) and out.get(60):
        (l30, h30), (l60, h60) = out[30], out[60]
        a30 = (0 if l30 is None else l30 / 30, h30 / 30)
        a60 = (0 if l60 is None else l60 / 60, h60 / 60)
        overlap = max(a30[0], a60[0]) < min(a30[1], a60[1])
        print(f"\nA/S brackets: S=30 {a30[0]:.3f}-{a30[1]:.3f}, S=60 {a60[0]:.3f}-{a60[1]:.3f}; overlap: {overlap}")
        print("(pre-declared: 'roughly the same' = the two brackets overlap)")


def cmd_posthoc(lr):
    adam = load("fixedn_N*.jsonl")
    sgd = load(f"posthoc_sgd_fixedn_N*.jsonl")
    Ns, As, cells_s = table_fixedn(sgd, f"POST HOC: SGD lr={lr}, L=6, S=30, seeds 0-2")
    adam3 = [r for r in adam if r["seed"] < 3 and r["fixed_n"] in Ns]
    _, _, cells_a3 = table_fixedn(adam3, "Adam at the same N, seeds 0-2")
    _, _, cells_a10 = table_fixedn([r for r in adam if r["fixed_n"] in Ns], "Adam at the same N, all 10 seeds")
    print("\nPre-declared 'flip' check per N: a pair of A separated by >= 0.05 under Adam (seeds 0-2) that is separated "
          "by >= 0.05 in the opposite direction under SGD")
    for n in Ns:
        a_means = {A: cells_a3[(A, n)][:2] for A in As if (A, n) in cells_a3 and (A, n) in cells_s}
        s_means = {A: cells_s[(A, n)][:2] for A in As if (A, n) in cells_s}
        flips, pairs = [], 0
        for i, a in enumerate(sorted(a_means)):
            for b in sorted(a_means)[i + 1:]:
                da, ds = a_means[b][0] - a_means[a][0], s_means[b][0] - s_means[a][0]
                pairs += 1
                if (da >= 0.05 and ds <= -0.05) or (da <= -0.05 and ds >= 0.05):
                    flips.append((a, b, da, ds))
        print(f"  N={n}: {len(flips)} flipped of {pairs} pairs" + "".join(
            f"; A={b} vs A={a}: Adam {da:+.2f}, SGD {ds:+.2f}" for a, b, da, ds in flips))


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"sgd": lambda: cmd_sgd(sys.argv[2]), "fixedn": cmd_fixedn, "envsize": lambda: cmd_envsize(*sys.argv[2:4]),
     "posthoc_sgd": lambda: cmd_posthoc(sys.argv[2])}[cmd]()

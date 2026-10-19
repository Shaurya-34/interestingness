"""Choose the SGD learning rate from TRAINING metrics only (train accuracy, train loss, loss spikes).

An lr is stable iff in every run: the loss is finite at every epoch, final train accuracy is 100%, and the train loss
never rises more than SPIKE nats above its running minimum. The chosen lr is the largest stable one.
This script deliberately prints no held-out metric. Usage: python select_sgd_lr.py results/sgd_lr*.jsonl
"""
import json
import sys

import numpy as np

SPIKE = 0.1
runs = {}
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    runs[rows[0]["lr"]] = rows

print(f"{'lr':>6} {'runs':>5} {'finite':>7} {'acc=100%':>9} {'max spike':>10} {'epochs mean/max':>16} {'final loss max':>15}  stable")
stable = []
for lr in sorted(runs):
    rs = runs[lr]
    finite = sum(r["loss_finite"] for r in rs)
    full = sum(r["train_acc"] == 1.0 for r in rs)  # NaN (diverged) counts as not full
    spike = max(r["max_loss_spike"] for r in rs)
    ep = [r["epochs_used"] for r in rs]
    ok = finite == len(rs) and full == len(rs) and spike <= SPIKE
    stable.append(lr) if ok else None
    print(f"{lr:6.2f} {len(rs):5d} {finite:7d} {full:9d} {spike:10.3f} {np.mean(ep):8.0f}/{max(ep):<7d} "
          f"{max(r['train_loss_final'] for r in rs):15.4f}  {ok}")
print(f"\nchosen lr (largest stable): {max(stable) if stable else 'NONE STABLE'}")

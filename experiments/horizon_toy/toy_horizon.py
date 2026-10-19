#!/usr/bin/env python3
"""Toy experiment: prediction horizon vs internalization.

Setting follows Ratzon & Barak (arXiv 2511.09290, Sec. 3.1): S states on a line,
input = onehot(state) + onehot(action), target = onehot(state + action),
action a in [-A, A]. A is the "prediction horizon". The latent structure (a line)
is never given to the network. Deep linear net, cross-entropy.

Additions that are NOT in the paper (ours):
  * held-out (state, action) pairs scored for accuracy AND code length in bits
  * "compression progress" CP = log2(S) - mean NLL(bits), on train pairs and on held-out pairs
  * --fixed-n: same number of training rows at every A (separates horizon from data quantity)
  * --forward-only: actions 0..A only ("predict k steps ahead", no backwards jumps)
numpy only; no torch needed.
"""
import argparse, json, os, time
import numpy as np


def make_pairs(S, A, fwd):
    lo = 0 if fwd else -A
    return np.array([(s, a) for s in range(S) for a in range(lo, A + 1) if 0 <= s + a < S])


def encode(P, S, A, fwd):
    na = (A + 1) if fwd else (2 * A + 1)
    off = 0 if fwd else A
    X = np.zeros((len(P), S + na))
    X[np.arange(len(P)), P[:, 0]] = 1
    X[np.arange(len(P)), S + P[:, 1] + off] = 1
    return X, P[:, 0] + P[:, 1]


def forward(Ws, X):
    hs = [X]
    for W in Ws:
        hs.append(hs[-1] @ W.T)
    return hs


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def save_ckpt(path, Ws, m, v, t):
    """Atomic checkpoint: weights, Adam moments and the epoch counter (added; not in the original)."""
    tmp = path + ".tmp.npz"
    np.savez(tmp, t=t, **{f"W{i}": W for i, W in enumerate(Ws)}, **{f"m{i}": x for i, x in enumerate(m)},
             **{f"v{i}": x for i, x in enumerate(v)})
    os.replace(tmp, path)


def train(Ws, X, y, S, epochs, lr, ckpt=None, ckpt_every=500):
    Y = np.eye(S)[y]
    m = [np.zeros_like(W) for W in Ws]
    v = [np.zeros_like(W) for W in Ws]
    b1, b2, eps = 0.9, 0.999, 1e-8
    N = len(X)
    t0 = 0
    if ckpt and os.path.exists(ckpt):  # resume exactly where an interrupted run stopped
        with np.load(ckpt) as z:  # closed right away: Windows cannot replace an open file at the next save
            t0 = int(z["t"])
            for i in range(len(Ws)):
                Ws[i][...] = z[f"W{i}"]
                m[i], v[i] = z[f"m{i}"].copy(), z[f"v{i}"].copy()
    for t in range(t0 + 1, epochs + 1):
        hs = forward(Ws, X)
        d = (np.exp(log_softmax(hs[-1])) - Y) / N
        grads = [None] * len(Ws)
        for i in reversed(range(len(Ws))):
            grads[i] = d.T @ hs[i]
            d = d @ Ws[i]
        for i, g in enumerate(grads):
            m[i] = b1 * m[i] + (1 - b1) * g
            v[i] = b2 * v[i] + (1 - b2) * g * g
            Ws[i] -= lr * (m[i] / (1 - b1 ** t)) / (np.sqrt(v[i] / (1 - b2 ** t)) + eps)
        if ckpt and t % ckpt_every == 0 and t < epochs:
            save_ckpt(ckpt, Ws, m, v, t)
    return Ws


def train_sgd(Ws, X, y, S, epochs, lr, tol):
    """Full-batch gradient descent on the same loss and init as `train` (added for --opt sgd, not in the original).

    Stops early once train accuracy is 100% and train loss <= tol, else after `epochs`. Also returns training-only
    diagnostics used to choose the learning rate: epochs used, final loss, whether the loss stayed finite, and the
    largest rise of the loss above its running minimum.
    """
    Y = np.eye(S)[y]
    N = len(X)
    run_min, max_spike, finite, t = np.inf, 0.0, True, 0
    for t in range(epochs + 1):
        hs = forward(Ws, X)
        logp = log_softmax(hs[-1])
        loss = float(-logp[np.arange(N), y].mean())
        if not np.isfinite(loss):
            finite = False
            break
        max_spike = max(max_spike, loss - run_min) if np.isfinite(run_min) else 0.0
        run_min = min(run_min, loss)
        if t == epochs or (loss <= tol and bool((logp.argmax(1) == y).all())):
            break
        d = (np.exp(logp) - Y) / N
        grads = [None] * len(Ws)
        for i in reversed(range(len(Ws))):
            grads[i] = d.T @ hs[i]
            d = d @ Ws[i]
        for i, g in enumerate(grads):
            Ws[i] -= lr * g
    return Ws, dict(epochs_used=t, train_loss_final=loss, loss_finite=finite, max_loss_spike=float(max_spike))


def run_one(S, A, L, H, seed, epochs, lr, gain, fwd, fixed_n, ho_frac=0.1, opt="adam", tol=0.01,
            ckpt_dir=None, ckpt_every=500):
    rng = np.random.default_rng(seed)
    P = make_pairs(S, A, fwd)
    X, y = encode(P, S, A, fwd)
    perm = rng.permutation(len(P))
    nho = max(1, int(round(ho_frac * len(P))))
    ho, tr = perm[:nho], perm[nho:]
    if fixed_n is not None:
        tr = tr[:fixed_n]
    # keep only held-out pairs whose source, action and target were each seen in training
    # (so they are new COMBINATIONS, not new symbols)
    ok = (np.isin(P[ho, 0], P[tr, 0]) & np.isin(P[ho, 1], P[tr, 1]) & np.isin(y[ho], y[tr]))
    ho = ho[ok]
    dims = [X.shape[1]] + [H] * (L - 1) + [S]
    Ws = [rng.normal(0, gain * np.sqrt(2 / (i + o)), (o, i)) for i, o in zip(dims[:-1], dims[1:])]
    info = None
    if opt == "adam":
        ckpt = None
        if ckpt_dir:  # one checkpoint file per run; deleted when the run finishes
            os.makedirs(ckpt_dir, exist_ok=True)
            ckpt = os.path.join(ckpt_dir, f"S{S}_A{A}_L{L}_H{H}_s{seed}_e{epochs}_lr{lr}_g{gain}_f{int(fwd)}_n{fixed_n}.npz")
        Ws = train(Ws, X[tr], y[tr], S, epochs, lr, ckpt, ckpt_every)
        if ckpt and os.path.exists(ckpt):
            os.remove(ckpt)
    else:
        Ws, info = train_sgd(Ws, X[tr], y[tr], S, epochs, lr, tol)
        if not info["loss_finite"]:  # diverged: no meaningful metrics
            return dict(S=S, A=A, L=L, H=H, seed=seed, fwd=fwd, fixed_n=fixed_n, n_train=int(len(tr)),
                        n_heldout=int(len(ho)), opt=opt, lr=lr, train_acc=float("nan"), ho_acc=float("nan"), **info)
    hs = forward(Ws, X)
    logp = log_softmax(hs[-1])
    nll = -logp[np.arange(len(y)), y] / np.log(2)
    acc = logp.argmax(1) == y
    mae = np.abs(logp.argmax(1) - y)  # error in states along the line
    hid = hs[-2]
    Hc = hid - hid.mean(0)
    lam = np.linalg.eigvalsh(Hc.T @ Hc / len(Hc))
    PR = float(lam.sum() ** 2 / (lam ** 2).sum())
    U, sv, Vt = np.linalg.svd(Hc, full_matrices=False)
    pcs = Hc @ Vt[:3].T
    r2_1 = float(np.corrcoef(pcs[:, 0], y)[0, 1] ** 2)
    Z = np.c_[np.ones(len(y)), pcs]
    beta = np.linalg.lstsq(Z, y.astype(float), rcond=None)[0]
    r2_3 = float(1 - ((y - Z @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    base = np.log2(S)
    # robust coder: 99% model + 1% uniform, so one confident mistake costs at most log2(100*S) bits
    logp_mix = np.log(0.99 * np.exp(logp) + 0.01 / S)
    nll_mix = -logp_mix[np.arange(len(y)), y] / np.log(2)
    rec = dict(S=S, A=A, L=L, H=H, seed=seed, fwd=fwd, fixed_n=fixed_n, n_train=int(len(tr)),
               n_heldout=int(len(ho)), train_acc=float(acc[tr].mean()), ho_acc=float(acc[ho].mean()), ho_mae=float(mae[ho].mean()),
               PR=PR, R2_pc1=r2_1, R2_pc3=r2_3,
               CP_train=float(base - nll[tr].mean()), CP_heldout=float(base - nll[ho].mean()),
               CPm_train=float(base - nll_mix[tr].mean()), CPm_heldout=float(base - nll_mix[ho].mean()))
    rec.update(opt=opt, lr=lr, **(info or {}))  # added fields; the original fields above are unchanged
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, default=30)
    ap.add_argument("--A", type=int, nargs="+", default=[1, 2, 3, 5, 8, 10, 14])
    ap.add_argument("--L", type=int, nargs="+", default=[6])
    ap.add_argument("--H", type=int, default=48)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--gain", type=float, default=0.4)
    ap.add_argument("--forward-only", action="store_true")
    ap.add_argument("--fixed-n", type=int, default=None)
    ap.add_argument("--opt", choices=["adam", "sgd"], default="adam", help="sgd = full-batch GD (added, not in the original)")
    ap.add_argument("--tol", type=float, default=0.01, help="sgd early-stop train loss (with 100%% train accuracy)")
    ap.add_argument("--seed-start", type=int, default=0, help="first seed to run (resume after an interruption)")
    ap.add_argument("--ckpt-dir", default=None, help="save a checkpoint every --ckpt-every epochs and resume from it")
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--out", default="results.jsonl")
    a = ap.parse_args()
    with open(a.out, "a") as f:
        for L in a.L:
            for A in a.A:
                for s in range(a.seed_start, a.seeds):
                    t0 = time.time()
                    r = run_one(a.S, A, L, a.H, s, a.epochs, a.lr, a.gain, a.forward_only, a.fixed_n,
                                opt=a.opt, tol=a.tol, ckpt_dir=a.ckpt_dir, ckpt_every=a.ckpt_every)
                    r["secs"] = round(time.time() - t0, 1)
                    f.write(json.dumps(r) + "\n"); f.flush()
                    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

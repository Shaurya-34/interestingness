"""Checks that pause/resume is exact. Run: python test_resume.py   (about 1-2 minutes, uses temp files only)

1. Checkpoint inside a run: train 700 epochs with a checkpoint every 100 (last one at epoch 600), then start again
   from the checkpoint to epoch 1200; the weights must equal an uninterrupted 1200-epoch run bit for bit.
2. Kill and resume a sweep: start run_parallel, kill it (and its children) mid-run, rerun with --resume, and compare
   the merged file with an uninterrupted run, field by field except timing.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from toy_horizon import encode, make_pairs, train  # noqa: E402

tmp = Path(tempfile.mkdtemp(prefix="resume_test_"))

# ---- 1. checkpoint inside a run ----
S, A, L, H, gain = 30, 3, 6, 48, 0.4
P = make_pairs(S, A, False)
X, y = encode(P, S, A, False)
dims = [X.shape[1]] + [H] * (L - 1) + [S]


def init():
    r = np.random.default_rng(1)
    return [r.normal(0, gain * np.sqrt(2 / (i + o)), (o, i)) for i, o in zip(dims[:-1], dims[1:])]


ref = train(init(), X, y, S, 1200, 3e-3)
ck = str(tmp / "ck.npz")
train(init(), X, y, S, 700, 3e-3, ck, 100)  # "interrupted": leaves the epoch-600 checkpoint behind
assert os.path.exists(ck), "no checkpoint was written"
resumed = train(init(), X, y, S, 1200, 3e-3, ck, 100)  # fresh init, but continues from the checkpoint
same = all(np.array_equal(a, b) for a, b in zip(ref, resumed))
print(f"1. in-run checkpoint resume gives bit-identical weights: {same}")

# ---- 2. kill and resume a sweep ----
args = ["--A", "2", "3", "--L", "6", "--seeds", "4", "--epochs", "6000"]
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
run = [sys.executable, str(HERE / "run_parallel.py")]
ckdir = str(tmp / "ck")

clean = tmp / "clean.jsonl"
subprocess.run(run + ["--out", str(clean), "--"] + args, env=env, check=True, stdout=subprocess.DEVNULL)

part = tmp / "resumed.jsonl"
p = subprocess.Popen(run + ["--out", str(part), "--ckpt-dir", ckdir, "--ckpt-every", "500", "--"] + args, env=env,
                     stdout=subprocess.DEVNULL)
time.sleep(14)  # a few runs finish, others are mid-run
subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
p.wait()
parts = sorted(tmp.glob("resumed.part_*.jsonl"))
done = {q.name: sum(1 for _ in open(q)) for q in parts}
ckpts = sorted(Path(ckdir).glob("*.npz")) if Path(ckdir).exists() else []
print(f"   after the kill: finished runs per cell {done}, checkpoints on disk {len(ckpts)}, merged file exists: {part.exists()}")
assert not part.exists(), "the merged file must not exist before every cell is complete"
assert sum(done.values()) < 8, "kill came too late to test anything"

subprocess.run(run + ["--out", str(part), "--ckpt-dir", ckdir, "--ckpt-every", "500", "--resume", "--"] + args, env=env,
               check=True, stdout=subprocess.DEVNULL)
strip = lambda f: [{k: v for k, v in json.loads(l).items() if k != "secs"} for l in open(f)]
equal = strip(clean) == strip(part)
print(f"2. kill + --resume gives a merged file identical to an uninterrupted run (all fields except timing): {equal}")
print(f"   rows: {len(strip(part))}; leftover checkpoints: {len(list(Path(ckdir).glob('*.npz')))}")
sys.exit(0 if same and equal else 1)

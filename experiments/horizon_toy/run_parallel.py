"""Run toy_horizon.py as one process per (L, A) cell and merge the parts in the sequential order.

Each toy run depends only on its own arguments and seed, so splitting by cell gives the same rows as one
sequential call, written in the same order (L outer, then A, then seed). BLAS is pinned to one thread per process.

Usage: python run_parallel.py --out results/main.jsonl --jobs 16 -- --A 1 2 3 --L 6 2 --seeds 5 [other toy args]
Everything after `--` is passed to toy_horizon.py; --A and --L must be given there.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=16)
    args, rest = ap.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    toy = argparse.ArgumentParser(add_help=False)
    toy.add_argument("--A", type=int, nargs="+", required=True)
    toy.add_argument("--L", type=int, nargs="+", required=True)
    toy.add_argument("--out")
    t, passthrough = toy.parse_known_args(rest)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    cells = [(L, A) for L in t.L for A in t.A]
    parts = {c: out.with_name(f"{out.stem}.part_L{c[0]}_A{c[1]}.jsonl") for c in cells}
    running, queue, t0 = {}, list(cells), time.time()
    while queue or running:
        while queue and len(running) < args.jobs:
            L, A = queue.pop(0)
            parts[(L, A)].unlink(missing_ok=True)
            cmd = [sys.executable, str(HERE / "toy_horizon.py"), *passthrough, "--L", str(L), "--A", str(A),
                   "--out", str(parts[(L, A)])]
            running[(L, A)] = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL)
        for c, p in list(running.items()):
            if p.poll() is not None:
                if p.returncode != 0:
                    raise SystemExit(f"cell L={c[0]} A={c[1]} failed with exit code {p.returncode}")
                del running[c]
                print(f"[{time.time() - t0:6.0f}s] finished L={c[0]} A={c[1]}", flush=True)
        time.sleep(0.5)
    with open(out, "w") as f:
        for c in cells:
            f.write(parts[c].read_text())
            parts[c].unlink()
    print(f"merged {len(cells)} cells into {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

"""Run toy_horizon.py as one process per (L, A) cell and merge the parts in the sequential order.

Each toy run depends only on its own arguments and seed, so splitting by cell gives the same rows as one
sequential call, written in the same order (L outer, then A, then seed). BLAS is pinned to one thread per process.

Usage: python run_parallel.py --out results/main.jsonl --jobs 16 -- --A 1 2 3 --L 6 2 --seeds 5 [other toy args]
Everything after `--` is passed to toy_horizon.py; --A, --L and --seeds should be given there.

Pause and resume. Every finished run is appended to a per-cell part file (results/<out>.part_L*_A*.jsonl) the moment
it finishes, so stopping loses only the runs in progress. To pause: Ctrl+C, or kill the python processes. To resume:
rerun the SAME command with --resume added; finished seeds are kept and only the missing ones run. Add
--ckpt-dir DIR [--ckpt-every N] (before the `--`) to also checkpoint inside a run (weights, Adam moments, epoch), so
an interrupted run continues from its last checkpoint instead of from epoch 0. The merged file is only written when
every cell is complete.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def done_seeds(part):
    """Number of finished seeds in a part file; they must be 0..k-1 because a cell runs its seeds in order."""
    if not part.exists():
        return 0
    lines = part.read_text().splitlines()
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise SystemExit(f"{part} is corrupt at line {i + 1}")
            print(f"  dropping a half-written last line in {part.name}", flush=True)
            part.write_text("".join(json.dumps(r) + "\n" for r in rows))
    if [r["seed"] for r in rows] != list(range(len(rows))):
        raise SystemExit(f"{part} does not hold seeds 0..{len(rows) - 1} in order; refusing to resume")
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--resume", action="store_true", help="keep finished seeds and run only the missing ones")
    ap.add_argument("--ckpt-dir", default=None, help="checkpoint inside each run so an interrupted run resumes")
    ap.add_argument("--ckpt-every", type=int, default=500)
    args, rest = ap.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    toy = argparse.ArgumentParser(add_help=False)
    toy.add_argument("--A", type=int, nargs="+", required=True)
    toy.add_argument("--L", type=int, nargs="+", required=True)
    toy.add_argument("--seeds", type=int, default=3)  # same default as toy_horizon.py
    toy.add_argument("--out")
    t, passthrough = toy.parse_known_args(rest)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    cells = [(L, A) for L in t.L for A in t.A]
    parts = {c: out.with_name(f"{out.stem}.part_L{c[0]}_A{c[1]}.jsonl") for c in cells}
    if args.resume and out.exists():
        if len(out.read_text().splitlines()) == len(cells) * t.seeds:
            print(f"{out} is already complete; nothing to do")
            return
    if not args.resume:
        out.unlink(missing_ok=True)
        for p in parts.values():
            p.unlink(missing_ok=True)
    start = {c: done_seeds(parts[c]) for c in cells}
    if args.resume:
        print("resuming: finished seeds per cell: " + ", ".join(
            f"L{c[0]}A{c[1]}={k}/{t.seeds}" for c, k in start.items()), flush=True)

    running, queue, t0 = {}, [c for c in cells if start[c] < t.seeds], time.time()
    while queue or running:
        while queue and len(running) < args.jobs:
            L, A = queue.pop(0)
            cmd = [sys.executable, str(HERE / "toy_horizon.py"), *passthrough, "--L", str(L), "--A", str(A),
                   "--seeds", str(t.seeds), "--seed-start", str(start[(L, A)]), "--out", str(parts[(L, A)])]
            if args.ckpt_dir:
                cmd += ["--ckpt-dir", args.ckpt_dir, "--ckpt-every", str(args.ckpt_every)]
            running[(L, A)] = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL)
        for c, p in list(running.items()):
            if p.poll() is not None:
                if p.returncode != 0:
                    raise SystemExit(f"cell L={c[0]} A={c[1]} failed with exit code {p.returncode}")
                del running[c]
                print(f"[{time.time() - t0:6.0f}s] finished L={c[0]} A={c[1]}", flush=True)
        time.sleep(0.5)
    for c in cells:
        if done_seeds(parts[c]) != t.seeds:
            raise SystemExit(f"cell L={c[0]} A={c[1]} did not produce {t.seeds} seeds")
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text("".join(parts[c].read_text() for c in cells))
    os.replace(tmp, out)
    for c in cells:
        parts[c].unlink()
    print(f"merged {len(cells)} cells into {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

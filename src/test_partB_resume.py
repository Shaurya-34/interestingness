"""Pause/resume test for exp3_partB.py (GPU, about 8 minutes; temp folders only). Run: python test_partB_resume.py

A  3 ideas uninterrupted.
B  same 3 ideas; a STOP file is present at start so the run stops after idea 1; STOP deleted; rerun -> must equal A.
C  same 3 ideas; Ctrl+Break (the Windows analogue of Ctrl+C, same handler) sent after the first file appears; the run must
   finish its current idea and exit; one finished file is then truncated (a half-written file); rerun -> must equal A.
D  rerun in A's folder with a different lr -> must refuse (manifest differs) and leave the files untouched.
"Equal" = same header (except timing), same token offsets, and all stored NLL arrays within 1e-6 nats; the max difference is printed.
"""
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from exp3_partB import STOP_FILE, read_idea  # noqa: E402

PY = ROOT / ".venv-cuda" / "Scripts" / "python.exe"
IDS = "702,776,64"
tmp = Path(tempfile.mkdtemp(prefix="partB_resume_"))
env = dict(os.environ, PYTHONIOENCODING="utf-8")
assert not STOP_FILE.exists(), "a STOP file is present in the repo root; remove it first"


def run(out, extra=(), flags=0, wait=True):
    cmd = [str(PY), str(HERE / "exp3_partB.py"), "--out", str(out), "--only-ids", IDS, *extra]
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", creationflags=flags)
    if not wait:
        return p
    out_txt = p.communicate()[0]
    return p.returncode, out_txt


def nfiles(d):
    return len(list(Path(d).glob("*.jsonl.gz")))


def compare(da, db):
    worst, ok = 0.0, True
    for i in [int(x) for x in IDS.split(",")]:
        ha, aa = read_idea(Path(da) / f"{i:04d}.jsonl.gz")
        hb, ab = read_idea(Path(db) / f"{i:04d}.jsonl.gz")
        ha.pop("secs"), hb.pop("secs")
        ok &= ha == hb and len(aa) == len(ab)
        for x, y in zip(aa, ab):
            ok &= x["a"] == y["a"] and x["off"] == y["off"]
            worst = max(worst, float(np.abs(x["base"] - y["base"]).max()))
            for c in x["nll"]:
                for k in x["nll"][c]:
                    worst = max(worst, float(np.abs(x["nll"][c][k] - y["nll"][c][k]).max()))
    return ok and worst <= 1e-6, worst


A, B, C = tmp / "A", tmp / "B", tmp / "C"
t0 = time.time()
rc, _ = run(A)
print(f"A uninterrupted: exit {rc}, files {nfiles(A)}, {time.time() - t0:.0f}s", flush=True)

STOP_FILE.touch()
try:
    rc, txt = run(B)
finally:
    STOP_FILE.unlink()
n1 = nfiles(B)
print(f"B first run with STOP present: exit {rc}, files {n1} (expected 1); says 'stopping': {'stopping after idea' in txt}", flush=True)
rc, txt = run(B)
same, worst = compare(A, B)
print(f"B after resume: exit {rc}, files {nfiles(B)}, skipped as done: {'1/3 ideas already done' in txt}; "
      f"identical to A: {same} (max |diff| {worst:.2e} nats)", flush=True)

p = run(C, flags=subprocess.CREATE_NEW_PROCESS_GROUP, wait=False)
t1 = time.time()
while nfiles(C) < 1 and p.poll() is None and time.time() - t1 < 300:
    time.sleep(1)
p.send_signal(signal.CTRL_BREAK_EVENT)
txt = p.communicate()[0]
n_c = nfiles(C)
print(f"C Ctrl+Break after first file: exit {p.returncode}, files {n_c} (1 or 2 expected; the idea in progress is finished), "
      f"says 'pause requested': {'pause requested' in txt}", flush=True)
victim = sorted(C.glob("*.jsonl.gz"))[0]
victim.write_bytes(victim.read_bytes()[:2000])  # a half-written/corrupt finished file
rc, txt = run(C)
same, worst = compare(A, C)
print(f"C after resume with one corrupted file: exit {rc}, files {nfiles(C)}; identical to A: {same} (max |diff| {worst:.2e} nats)", flush=True)

before = sorted((f.name, f.stat().st_mtime_ns) for f in A.glob("*.jsonl.gz"))
rc, txt = run(A, extra=("--lr", "1e-4"))
after = sorted((f.name, f.stat().st_mtime_ns) for f in A.glob("*.jsonl.gz"))
print(f"D different lr in A's folder: exit {rc} (non-zero expected), refused: {'REFUSING' in txt}, files untouched: {before == after}", flush=True)
shutil.rmtree(tmp, ignore_errors=True)

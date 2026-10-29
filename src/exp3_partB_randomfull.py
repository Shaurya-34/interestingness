"""Post hoc control for Experiment 3 Part B: condition random_full (see log.md, 2026-10-29, declared before any run).

random_full = the Experiment 1 `random` text: a random other train idea j (same draw and seed stream as random_short, token length >= the
real idea's) cut to the real idea's token length. Everything else is exp3_partB.py, which is reused UNCHANGED (same script hash as the
existing runs): this wrapper only swaps the condition and refuses to run if its manifest differs from results/partB/manifest.json in
anything but the condition. Pause/resume, STOP file, atomic per-idea files and determinism settings are those of exp3_partB.py.
Usage (GPU venv): python exp3_partB_randomfull.py --stats          (construction check, writes results/exp3_randomfull_construction.txt)
                  python exp3_partB_randomfull.py [--out DIR]     (default results/partB_randomfull)
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp3_partB as B  # noqa: E402
from score_ideas import idea_text  # noqa: E402

REF = B.ROOT / "results" / "partB" / "manifest.json"
ALLOWED = {"conditions", "control", "wrapper_sha256", "git_commit", "created"}
_orig_build = B.Ctx.build_texts
_orig_manifest = B.make_manifest


def build_texts(self, i):
    """Experiment 1's own draw (shuffle, then j), then random_full = other[:len(real)] exactly as in score_ideas.py."""
    texts, meta = _orig_build(self, i)
    other = self.enc(idea_text(self.ideas[meta["random_idea"]]))
    return {"random_full": other[:len(texts["real"])]}, dict(meta)


def make_manifest(args, ids, budget, k_list, which):
    m = _orig_manifest(args, ids, budget, k_list, which)
    ref = json.loads(REF.read_text(encoding="utf-8"))
    allowed = ALLOWED | ({"idea_ids"} if args.only_ids else set())  # --only-ids is for tests only
    diff = sorted(k for k in set(m) | set(ref) if k not in allowed and m.get(k) != ref.get(k))
    if diff:
        sys.exit(f"REFUSING: manifest differs from results/partB in {diff}")
    m["conditions"] = ["random_full"]
    m["control"] = "random_full, post hoc (log.md 2026-10-29)"
    m["wrapper_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return m


def stats():
    c = B.Ctx()
    ids = B.low_high_order(c.ideas)
    mism, fallback = [], 0
    for i in ids:
        texts, meta = build_texts(c, i)
        fallback += meta["random_fallback"]
        d = len(texts["random_full"]) - c.idea_tok_len[i]
        if d:
            mism.append((i, d))
    out = [f"random_full construction check, {len(ids)} low/high train ideas",
           f"exact token-length match with the real idea: {len(ids) - len(mism)} of {len(ids)} (fallback draws: {fallback})",
           f"ideas with a length mismatch: {len(mism)}; max |mismatch|: {max([abs(d) for _, d in mism], default=0)} tokens"
           + (f" (ideas {[i for i, _ in mism][:10]}, mismatch {[d for _, d in mism][:10]})" if mism else "")]
    stored = {}
    for l in (B.ROOT / "results" / "scored_ideas.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(l)
        stored[r["idx"]] = r
    same = sum(len(build_texts(c, i)[0]["random_full"]) == r["tok_len"]["random"] for i, r in stored.items())
    out.append(f"token length equals Experiment 1's stored `random` prefix length: {same} of {len(stored)} scored ideas")
    pick, _ = B.sanity_picks()
    worst = 0.0
    for i in pick:
        ei = json.loads(B.E_FILE.read_text(encoding="utf-8"))[str(i)]
        union = sorted(set(ei["E_minilm"]) | set(ei["E_tfidf"]))
        aids = [c.abstract(a, B.ABSTRACT_BUDGET)[0] for a in union]
        c.reload()
        nll = B.score_abstracts(c.model, c.bos + build_texts(c, i)[0]["random_full"] + c.sep, aids)
        for n, a in enumerate(union):
            worst = max(worst, abs(float(nll[n].mean()) - stored[i]["nll"][str(a)]["random"]))
    out.append(f"in-context NLL under bos + random_full + sep vs Experiment 1's stored `random` NLL, 5 ideas {pick}: "
               f"max |diff| {worst:.2e} nats/token (limit 2e-3) -> {'PASS' if worst < 2e-3 else 'FAIL'}")
    text = "\n".join(out)
    print(text)
    (B.ROOT / "results" / "exp3_randomfull_construction.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(B.ROOT / "results" / "partB_randomfull"))
    ap.add_argument("--only-ids", default=None)
    ap.add_argument("--lr", type=float, default=B.LR)
    ap.add_argument("--force-new-run", action="store_true")
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args()
    a.full = False
    B.Ctx.build_texts = build_texts
    B.CONDS = ["random_full"]
    B.make_manifest = make_manifest
    stats() if a.stats else B.run(a)

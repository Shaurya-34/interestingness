"""Experiment 3, Part B: learning-based compression progress (see plan.md "Experiment 3" and the Part B amendment in log.md).

For each idea and each condition (real idea, topic_only, random_short): reload the ORIGINAL pythia-160m weights, fresh AdamW
(lr 1e-5 after the sanity check, weight decay 0, default betas), train on BOS + text with one full-batch step per update, and after k = 1, 2, 4, 8
cumulative steps score the idea's E abstracts with the prefix BOS + "\\n\\n" (NO idea in the prefix, no KV-cache reuse).
V_before = the same scorer under the original weights. Per-token NLLs and token offsets are stored so that T-old / T0 / T1 / T2
tiers and position buckets can be computed afterwards by a separate script (no label is read or printed here).

Usage (GPU venv): python exp3_partB.py [--out DIR] [--full] [--only-ids 1,2,3] [--lr 5e-5] [--force-new-run]
                  python exp3_partB.py --sanity       (5 ideas, training-side checks only)
Pause: Ctrl+C, or create a file named STOP in the repo root; the current idea is finished and saved, then the run exits.
       Delete STOP and rerun the same command to continue. A STOP file present at start stops after the first idea.
Unit of work = one idea -> <out>/<idea_id>.jsonl.gz (temp file + rename). Seeds depend on (0, idea_id, condition) only.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS (checked by test_partB_resume.py)

import argparse  # noqa: E402
import base64  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_ideas import ABSTRACT_BUDGET, K, MODELS, ROOT, SEED, THRESHOLD, TRAIN, idea_text, topic_keywords  # noqa: E402

STOP_FILE = ROOT / "STOP"
E_FILE = ROOT / "results" / "exp3_E_sets.json"
K_LIST = [1, 2, 4, 8]
CONDS = ["real", "topic_only", "random_short"]
LR = 1e-5  # was 5e-5; changed after the sanity check failed (log.md 2026-10-22)
CHUNK = 8
DEV = "cuda"
torch.use_deterministic_algorithms(True)
torch.backends.cuda.enable_flash_sdp(False)  # math SDPA backend only: the memory-efficient and flash backward passes are
torch.backends.cuda.enable_mem_efficient_sdp(False)  # non-deterministic (forward and backward use the same switches)
torch.backends.cuda.enable_math_sdp(True)


def b64(a):
    return base64.b64encode(np.asarray(a, "<f4").tobytes()).decode()


def unb64(s):
    return np.frombuffer(base64.b64decode(s), "<f4")


def derive_seed(i, cond):
    return int(hashlib.sha256(f"{SEED}:{i}:{cond}".encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------- ideas and E
def low_high_order(ideas):
    ids = sorted(i for i, r in enumerate(ideas) if r["novelty_score"] in (1, 2, 4, 5))  # label only picks WHICH ideas
    random.Random(SEED).shuffle(ids)  # fixed order, seed 0
    return ids


def build_E(ids, ideas, subs):
    """Same construction as score_ideas.py (lines 86-95), for an arbitrary list of ideas."""
    sel = np.array(ids)
    S = np.load(ROOT / "data" / "emb_train_ideas.npy")[sel] @ np.load(ROOT / "data" / "emb_iclr2024_abstracts.npy").T
    excluded = S >= THRESHOLD
    S_m = np.where(excluded, -np.inf, S)
    top_m = np.argsort(-S_m, axis=1)[:, :K]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    vec.fit([s["abstract"] for s in subs] + [idea_text(r) for r in ideas])
    S_t = (vec.transform([idea_text(ideas[i]) for i in sel]) @ vec.transform([s["abstract"] for s in subs]).T).toarray()
    S_t = np.where(excluded, -np.inf, S_t)
    top_t = np.argsort(-S_t, axis=1)[:, :K]
    return {str(i): {"E_minilm": [int(a) for a in top_m[n]], "E_tfidf": [int(a) for a in top_t[n]],
                     "sim_minilm": [float(S[n, a]) for a in top_m[n]], "sim_tfidf": [float(S_t[n, a]) for a in top_t[n]],
                     "n_excluded": int(excluded[n].sum())} for n, i in enumerate(ids)}


def load_E(ideas, subs):
    """All low/high ideas; cached in results/exp3_E_sets.json (the manifest records its hash)."""
    ids = sorted(i for i, r in enumerate(ideas) if r["novelty_score"] in (1, 2, 4, 5))
    if E_FILE.exists():
        E = json.loads(E_FILE.read_text(encoding="utf-8"))
        if sorted(int(k) for k in E) == ids:
            return E
    E = build_E(ids, ideas, subs)
    E_FILE.write_text(json.dumps(E), encoding="utf-8")
    return E


class Ctx:
    def __init__(self):
        self.ideas = json.loads(TRAIN.read_text(encoding="utf-8"))  # train split only; test.json is never opened
        self.subs = json.loads((ROOT / "data" / "iclr2024_submissions.json").read_text(encoding="utf-8"))
        self.tok = AutoTokenizer.from_pretrained(MODELS["160m"], local_files_only=True)
        self.enc = lambda s: self.tok(s, add_special_tokens=False)["input_ids"]
        self.bos, self.sep = [self.tok.eos_token_id], self.enc("\n\n")
        self.keywords = topic_keywords(self.ideas)
        self.idea_tok_len = [len(self.enc(idea_text(r))) for r in self.ideas]
        self.model = AutoModelForCausalLM.from_pretrained(MODELS["160m"], local_files_only=True,
                                                          dtype=torch.float32).to(DEV)
        assert float(getattr(self.model.config, "hidden_dropout", 0.0)) == 0.0
        assert float(getattr(self.model.config, "attention_dropout", 0.0)) == 0.0
        self.cpu_sd = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        self._abs = {}

    def reload(self):
        self.model.load_state_dict(self.cpu_sd)

    def abstract(self, a, budget):
        """(token ids, char offsets) of ICLR 2024 abstract a, first `budget` tokens (None = whole abstract)."""
        key = (a, budget)
        if key not in self._abs:
            e = self.tok(self.subs[a]["abstract"], add_special_tokens=False, return_offsets_mapping=True)
            ids, off = e["input_ids"], [list(o) for o in e["offset_mapping"]]
            self._abs[key] = (ids[:budget], off[:budget]) if budget else (ids, off)
        return self._abs[key]

    def build_texts(self, i):
        """Training texts for the three conditions, built with the same code and seed as score_ideas.py."""
        r = self.ideas[i]
        rng = random.Random(f"{SEED}:{i}")
        real = self.enc(idea_text(r))
        words = idea_text(r).split()
        rng.shuffle(words)  # consumed only to advance the stream exactly as in score_ideas.py
        topic = self.enc(", ".join(self.keywords[i]))
        fallback = False
        for _ in range(2000):
            j = rng.randrange(len(self.ideas))
            if j != i and self.idea_tok_len[j] >= len(real):
                break
        else:
            fallback = True
            j = max((k for k in range(len(self.ideas)) if k != i), key=lambda k: self.idea_tok_len[k])
        other = self.enc(idea_text(self.ideas[j]))
        return {"real": real, "topic_only": topic, "random_short": other[:len(topic)]}, \
            {"random_idea": j, "random_fallback": fallback}


# ---------------------------------------------------------------- scoring and training
@torch.inference_mode()
def score_abstracts(model, prefix, abs_ids, chunk=CHUNK):
    """Per-token NLL (nats) of each abstract given `prefix` (full forward pass, no cache, model in eval mode)."""
    model.eval()
    order = sorted(range(len(abs_ids)), key=lambda k: len(abs_ids[k]))
    out = [None] * len(abs_ids)
    P = len(prefix)
    pre = torch.tensor(prefix, device=DEV)
    for s in range(0, len(order), chunk):
        ks = order[s:s + chunk]
        L = max(len(abs_ids[k]) for k in ks)
        batch = torch.zeros(len(ks), P + L, dtype=torch.long, device=DEV)
        batch[:, :P] = pre
        for b, k in enumerate(ks):
            batch[b, P:P + len(abs_ids[k])] = torch.tensor(abs_ids[k], device=DEV)
        lg = model(batch).logits.float()
        for b, k in enumerate(ks):
            n = len(abs_ids[k])
            out[k] = F.cross_entropy(lg[b, P - 1:P - 1 + n], batch[b, P:P + n], reduction="none").cpu().numpy()
        del lg
    return out


@torch.inference_mode()
def text_nll(model, ids):
    model.eval()
    t = torch.tensor([ids], device=DEV)
    return float(F.cross_entropy(model(t).logits[0, :-1].float(), t[0, 1:]))


def train_step(model, opt, ids):
    model.train()
    opt.zero_grad(set_to_none=True)
    t = torch.tensor([ids], device=DEV)
    loss = F.cross_entropy(model(t).logits[0, :-1].float(), t[0, 1:])
    loss.backward()
    opt.step()


def run_idea(c, i, E, k_list, budget, which, lr):
    """All conditions, all k, for one idea. Returns the in-memory result (arrays) for write_idea / the sanity check."""
    ei = E[str(i)]
    union = sorted(set(ei["E_minilm"]) | (set(ei["E_tfidf"]) if which == "both" else set()))
    toks = [c.abstract(a, budget) for a in union]
    aids = [t[0] for t in toks]
    texts, meta = c.build_texts(i)
    c.reload()
    v0 = score_abstracts(c.model, c.bos + c.sep, aids)
    res = {"idea_id": i, "union": union, "offsets": [t[1] for t in toks], "base": v0, "cond": {}, "train_nll": {},
           "prefix_tokens": {k: len(v) for k, v in texts.items()}, **meta}
    for cond in CONDS:
        ids = c.bos + texts[cond]
        c.reload()
        torch.manual_seed(derive_seed(i, cond))
        opt = torch.optim.AdamW(c.model.parameters(), lr=lr, weight_decay=0.0)  # fresh, default betas
        tn = {0: text_nll(c.model, ids)}
        res["cond"][cond] = {}
        for step in range(1, max(k_list) + 1):
            train_step(c.model, opt, ids)
            if step in k_list:
                tn[step] = text_nll(c.model, ids)
                res["cond"][cond][step] = score_abstracts(c.model, c.bos + c.sep, aids)
        res["train_nll"][cond] = tn
        del opt
    c.reload()
    return res


# ---------------------------------------------------------------- files
def write_idea(path, res, manifest_hash, secs):
    header = {"idea_id": res["idea_id"], "manifest_hash": manifest_hash, "union": res["union"],
              "prefix_tokens": res["prefix_tokens"], "random_idea": res["random_idea"],
              "random_fallback": res["random_fallback"], "train_nll": {c: {str(k): v for k, v in d.items()}
                                                                      for c, d in res["train_nll"].items()},
              "secs": round(secs, 2)}
    tmp = Path(str(path) + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        f.write(json.dumps(header) + "\n")
        for n, a in enumerate(res["union"]):
            f.write(json.dumps({"a": a, "n": len(res["base"][n]), "off": res["offsets"][n], "base": b64(res["base"][n]),
                                "nll": {c: {str(k): b64(v[n]) for k, v in d.items()} for c, d in res["cond"].items()}}) + "\n")
        f.write(json.dumps({"end": True, "n_abstracts": len(res["union"])}) + "\n")
    os.replace(tmp, path)


def read_idea(path):
    """-> (header, [abstract dicts with float32 arrays: base, nll[cond][k]]); raises on a truncated/corrupt file."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        lines = [json.loads(l) for l in f]
    header, end = lines[0], lines[-1]
    if not end.get("end") or end["n_abstracts"] != len(lines) - 2:
        raise ValueError("incomplete file")
    absts = []
    for d in lines[1:-1]:
        d["base"] = unb64(d["base"])
        d["nll"] = {c: {int(k): unb64(v) for k, v in dd.items()} for c, dd in d["nll"].items()}
        absts.append(d)
    return header, absts


def valid(path, manifest_hash):
    try:
        h, _ = read_idea(path)
        return h["manifest_hash"] == manifest_hash and path.name == f"{h['idea_id']:04d}.jsonl.gz"
    except Exception:
        return False


def make_manifest(args, ids, budget, k_list, which):
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"model": "EleutherAI/pythia-160m", "revision": "50f5173d932e8e61f858120bcb800b97af589f46", "dtype": "fp32",
            "optimizer": "AdamW", "lr": args.lr, "weight_decay": 0.0, "betas": [0.9, 0.999], "k_list": k_list,
            "conditions": CONDS, "tiers": ["T-old", "T0", "T1", "T2@0.60", "T2@0.70", "T2@0.80"],
            "e_file": str(E_FILE.relative_to(ROOT)), "e_file_sha256": hashlib.sha256(E_FILE.read_bytes()).hexdigest(),
            "which_E": which, "abstract_budget": budget, "threshold": THRESHOLD, "top_k": K, "seed": SEED,
            "script_sha256": sha, "torch": torch.__version__, "idea_ids": ids,
            "git_commit": git}  # git_commit and created are informational and not compared


IGNORED = ("git_commit", "created")


def manifest_hash(m):
    return hashlib.sha256(json.dumps({k: v for k, v in m.items() if k not in IGNORED}, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- run
STOP = {"flag": False}


def _on_signal(signum, frame):
    if STOP["flag"]:
        raise KeyboardInterrupt
    STOP["flag"] = True
    print("\npause requested: finishing the current idea, saving it, then exiting (press again to abort)", flush=True)


def run(args):
    out = Path(args.out) if args.out else ROOT / "results" / ("partB_full" if args.full else "partB")
    budget, k_list, which = (None, [4], "minilm") if args.full else (ABSTRACT_BUDGET, K_LIST, "both")
    c = Ctx()
    E = load_E(c.ideas, c.subs)
    ids = low_high_order(c.ideas)
    if args.only_ids:
        ids = [int(x) for x in args.only_ids.split(",")]
    man = make_manifest(args, ids, budget, k_list, which)
    mfile = out / "manifest.json"
    if args.force_new_run:
        out = Path(str(out) + "_new_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
        mfile = out / "manifest.json"
    out.mkdir(parents=True, exist_ok=True)
    if mfile.exists():
        old = json.loads(mfile.read_text(encoding="utf-8"))
        if manifest_hash(old) != manifest_hash(man):
            diff = [k for k in man if k not in IGNORED and old.get(k) != man[k]]
            sys.exit(f"REFUSING to resume in {out}: manifest differs in {diff}. Use --force-new-run (new folder) to start over.")
    else:
        man["created"] = datetime.now().isoformat(timespec="seconds")
        mfile.write_text(json.dumps(man, indent=1), encoding="utf-8")
    mh = manifest_hash(man)
    for t in out.glob("*.tmp"):
        t.unlink()  # half-written file from an interrupted run: redone from scratch
    paths = {i: out / f"{i:04d}.jsonl.gz" for i in ids}
    done = {i for i in ids if paths[i].exists() and valid(paths[i], mh)}
    for i in ids:
        if paths[i].exists() and i not in done:
            paths[i].unlink()
    todo = [i for i in ids if i not in done]
    print(f"{out}: {len(done)}/{len(ids)} ideas already done, {len(todo)} to run; k={k_list}, budget={budget}, lr={args.lr}",
          flush=True)
    if STOP_FILE.exists():
        print("STOP file present: will stop after the first idea (delete it to run to the end)", flush=True)
    signal.signal(signal.SIGINT, _on_signal)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _on_signal)
    times = []
    for i in todo:
        t0 = time.perf_counter()
        res = run_idea(c, i, E, k_list, budget, which, args.lr)
        write_idea(paths[i], res, mh, time.perf_counter() - t0)
        times.append(time.perf_counter() - t0)
        done.add(i)
        mean = np.mean(times[-20:])
        line = (f"{datetime.now():%H:%M:%S} {len(done)}/{len(ids)} idea {i:4d} {times[-1]:.1f}s (mean {mean:.1f}s) "
                f"ETA {(len(ids) - len(done)) * mean / 60:.1f} min  gpu peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
        print(line, flush=True)
        with open(out / "progress.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if STOP_FILE.exists() or STOP["flag"]:
            print(f"stopping after idea {i} ({len(done)}/{len(ids)} done); rerun the same command to continue", flush=True)
            return
    print(f"all {len(ids)} ideas done", flush=True)


# ---------------------------------------------------------------- sanity (training-side checks only)
def sanity_picks():
    stored = {}
    for l in (ROOT / "results" / "scored_ideas.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(l)
        stored[rec["idx"]] = rec
    return random.Random(SEED).sample(sorted(stored), 5), stored  # fixed seed, from the 300 ideas with stored no-idea NLLs


def _train(c, i, cond, ids, lr, steps):
    """Reload the original weights, fresh AdamW, `steps` full-batch steps (same seed rule as run_idea)."""
    c.reload()
    torch.manual_seed(derive_seed(i, cond))
    opt = torch.optim.AdamW(c.model.parameters(), lr=lr, weight_decay=0.0)
    for _ in range(steps):
        train_step(c.model, opt, ids)


def sanity(args):
    """Per learning rate, ONLY the two frozen checks: (1) training-text NLL of the real idea falls >= 10% by k = 4;
    (2) random_short E-NLL change at k = 8 is <= +0.5 nats/token. Only the real idea's training NLL and the random_short
    condition are computed; the real/topic_only E scores (the outcome) are never scored here."""
    c = Ctx()
    E = load_E(c.ideas, c.subs)
    pick, _ = sanity_picks()
    print(f"sanity ideas (fixed seed, not chosen by label): {pick}", flush=True)
    passing = []
    for lr in args.lrs:
        drops, changes = [], []
        for i in pick:
            ei = E[str(i)]
            union = sorted(set(ei["E_minilm"]) | set(ei["E_tfidf"]))
            aids = [c.abstract(a, ABSTRACT_BUDGET)[0] for a in union]
            texts, _ = c.build_texts(i)
            c.reload()
            v0 = score_abstracts(c.model, c.bos + c.sep, aids)
            ids = c.bos + texts["real"]
            c.reload()
            n0 = text_nll(c.model, ids)
            _train(c, i, "real", ids, lr, 4)
            drops.append(1 - text_nll(c.model, ids) / n0)
            _train(c, i, "random_short", c.bos + texts["random_short"], lr, 8)
            v8 = score_abstracts(c.model, c.bos + c.sep, aids)
            w = np.array([len(x) for x in v0])
            changes.append(float(np.average([float((b - a).mean()) for a, b in zip(v0, v8)], weights=w)))
        ok1, ok2 = all(d >= 0.10 for d in drops), all(x <= 0.5 for x in changes)
        print(f"lr {lr:g}: (1) real-idea training NLL drop by k=4: {[round(100 * d, 1) for d in drops]}% -> {'PASS' if ok1 else 'FAIL'}"
              f" | (2) random_short E-NLL change at k=8: {[round(x, 3) for x in changes]} nats/token -> {'PASS' if ok2 else 'FAIL'}", flush=True)
        if ok1 and ok2:
            passing.append(lr)
    print(f"largest lr passing both checks on all 5 ideas: {max(passing) if passing else 'NONE'}")


def impl_check(args):
    """Scorer/prefix checks that do not depend on lr: V_before vs the stored no-idea NLLs, random_short prefix rebuilt."""
    c = Ctx()
    E = load_E(c.ideas, c.subs)
    pick, stored = sanity_picks()
    w0 = wp = 0.0
    for i in pick:
        ei = E[str(i)]
        union = sorted(set(ei["E_minilm"]) | set(ei["E_tfidf"]))
        aids = [c.abstract(a, ABSTRACT_BUDGET)[0] for a in union]
        texts, _ = c.build_texts(i)
        assert len(texts["random_short"]) == stored[i]["tok_len"]["random_short"]
        assert len(texts["real"]) == stored[i]["tok_len"]["real"] and len(texts["topic_only"]) == stored[i]["tok_len"]["topic_only"]
        c.reload()
        v0 = score_abstracts(c.model, c.bos + c.sep, aids)
        cx = score_abstracts(c.model, c.bos + texts["random_short"] + c.sep, aids)
        for n, a in enumerate(union):
            w0 = max(w0, abs(float(v0[n].mean()) - stored[i]["nll"][str(a)]["base"]))
            wp = max(wp, abs(float(cx[n].mean()) - stored[i]["nll"][str(a)]["random_short"]))
    print(f"V_before vs stored no-idea NLL: max |diff| {w0:.2e}; random_short prefix rebuilt vs stored in-context NLL: "
          f"max |diff| {wp:.2e}; limit 2e-3 -> {'PASS' if max(w0, wp) < 2e-3 else 'FAIL'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--full", action="store_true", help="full-length abstracts, MiniLM E, k=4 only (sensitivity run)")
    ap.add_argument("--only-ids", default=None, help="comma-separated idea ids (tests only)")
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--force-new-run", action="store_true")
    ap.add_argument("--sanity", action="store_true", help="the two frozen sanity checks, per lr in --lrs")
    ap.add_argument("--lrs", type=float, nargs="+", default=[1e-5, 5e-6, 2e-6, 1e-6])
    ap.add_argument("--impl-check", action="store_true")
    a = ap.parse_args()
    if a.sanity:
        sanity(a)
    elif a.impl_check:
        impl_check(a)
    else:
        run(a)
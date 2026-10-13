"""Frozen-choices run: score train ideas on ICLR 2024 abstracts (see plan.md, "Frozen choices").

For each selected idea: E_minilm = top-20 MiniLM cosine and E_tfidf = top-20 TF-IDF cosine among the 2024
abstracts, after excluding abstracts with MiniLM cosine >= 0.80. Every abstract is scored under six prefixes
with Pythia-160M: base (no idea), real, topic_only, shuffled, random, random_short; the loss counts abstract
tokens only. The idea's prefix is run once and its KV cache is reused for all its abstracts (checked against a
naive full-sequence pass at startup). Results are appended per idea to results/scored_ideas.jsonl, so a larger
run reuses and resumes a smaller one. For real and topic_only the per-token NLLs are also saved, with a flag per
abstract token: 1 = its word appears in the idea ("copied"), 0 = it does not, -1 = not part of a word.

Usage: python score_ideas.py PER_CELL [--model 160m|1.4b] [--device cpu|cuda] [--dtype fp32|fp16]
                                      [--chunk N] [--out FILE] [--limit N]
  PER_CELL 25 -> 100 ideas, 75 -> 300 ideas. Defaults reproduce Experiment 1 (160m, CPU, fp32, chunk 8).
  --limit N scores at most N not-yet-scored ideas (in the fixed order) and stops. On CUDA out-of-memory the
  abstract batch is halved down to 1; this changes memory only, not the numbers.
Train split only; novelty_score only picks which ideas are scored, it is never model input.
"""
import argparse
import copy
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
TRAIN = Path(r"D:\RINoBench\data\final_benchmark_dataset\train.json")  # test.json is never opened
MODELS = {  # pinned revisions, local files only
    "160m": r"D:\interestingness\hf_cache\models--EleutherAI--pythia-160m\snapshots"
            r"\50f5173d932e8e61f858120bcb800b97af589f46",
    "1.4b": r"D:\interestingness\hf_cache\models--EleutherAI--pythia-1.4b\snapshots"
            r"\fedc38a16eea3bd36a96b906d78d11d2ce18ed79",
}
OUT = ROOT / "results" / "scored_ideas.jsonl"
SEED, THRESHOLD, K, ABSTRACT_BUDGET, CHUNK, MAX_PER_CELL = 0, 0.80, 20, 256, 8, 75
CONDS = ["real", "topic_only", "shuffled", "random", "random_short"]
CELLS = [("low", (1, 2), 2022), ("low", (1, 2), 2023), ("high", (4, 5), 2022), ("high", (4, 5), 2023)]


def idea_text(r):
    i = r["research_idea"]
    return " ".join([i["objective"], i["problem_statement"], i["solution_approach"]])


def topic_keywords(ideas):
    """TF-IDF keywords of each problem statement (IDF over the 1,104 train statements), best first, not padded."""
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    X = vec.fit_transform([r["research_idea"]["problem_statement"] for r in ideas])
    terms = np.array(vec.get_feature_names_out())
    out = []
    for i in range(X.shape[0]):
        row = X[i]
        order = sorted(zip(row.indices, row.data), key=lambda t: (-t[1], terms[t[0]]))
        out.append([terms[j] for j, _ in order])
    return out


def pick_ideas(ideas):
    """Per (low/high x year) cell a fixed shuffled order; the first 25 of each cell are the smoke test."""
    rng = random.Random(SEED)
    cells = {}
    for name, scores, year in CELLS:
        pool = [k for k, r in enumerate(ideas) if r["novelty_score"] in scores
                and int(r["venueid"].split("/")[1]) == year]
        cells[f"{name}-{year}"] = rng.sample(pool, MAX_PER_CELL)
        print(f"cell {name}-{year}: {len(pool)} eligible")
    return cells


def main(per_cell, model_name="160m", device="cpu", dtype="fp32", chunk=CHUNK, out=OUT, limit=None):
    out = Path(out)
    t_start = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    ideas = json.loads(TRAIN.read_text(encoding="utf-8"))
    subs = json.loads((ROOT / "data" / "iclr2024_submissions.json").read_text(encoding="utf-8"))
    cells = pick_ideas(ideas)
    order = [(c, r, cells[c][r]) for r in range(per_cell) for c in cells]  # rank-major: smoke test first
    sel = np.array([i for _, _, i in order])

    # --- E selection for the selected ideas ---
    S = np.load(ROOT / "data" / "emb_train_ideas.npy")[sel] @ np.load(ROOT / "data" / "emb_iclr2024_abstracts.npy").T
    excluded = S >= THRESHOLD
    S_m = np.where(excluded, -np.inf, S)
    top_m = np.argsort(-S_m, axis=1)[:, :K]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    vec.fit([s["abstract"] for s in subs] + [idea_text(r) for r in ideas])
    S_t = (vec.transform([idea_text(ideas[i]) for i in sel]) @ vec.transform([s["abstract"] for s in subs]).T).toarray()
    S_t = np.where(excluded, -np.inf, S_t)
    top_t = np.argsort(-S_t, axis=1)[:, :K]
    print(f"selected {len(sel)} ideas; abstracts excluded at >= {THRESHOLD}: {int(excluded.sum())} pairs "
          f"over {int(excluded.any(1).sum())} ideas; E built in {time.time() - t_start:.0f}s", flush=True)

    # --- model and prefixes ---
    path = MODELS[model_name]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype={"fp32": torch.float32, "fp16": torch.float16}[dtype]).eval().to(device)
    print(f"model pythia-{model_name} {dtype} on {device}, torch {torch.__version__}, abstract batch {chunk}", flush=True)
    state = {"chunk": chunk, "oom_events": 0}
    to_dev = lambda x: torch.tensor(x, device=device)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    bos, sep = [tok.eos_token_id], enc("\n\n")
    keywords = topic_keywords(ideas)
    idea_tok_len = [len(enc(idea_text(r))) for r in ideas]
    abs_ids, abs_text = {}, {}

    def abstract_ids(a):
        if a not in abs_ids:
            text = subs[a]["abstract"]
            e = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            abs_ids[a] = e["input_ids"][:ABSTRACT_BUDGET]  # same ids as enc(text)[:ABSTRACT_BUDGET]
            word_at = {}
            for m in re.finditer(r"[A-Za-z0-9]+", text):
                for c in range(m.start(), m.end()):
                    word_at[c] = m.group().lower()
            abs_text[a] = (text, e["offset_mapping"][:ABSTRACT_BUDGET], word_at)
        return abs_ids[a]

    @torch.inference_mode()
    def nll_many(prefix, abstracts):
        """Per-token NLL tensor of each abstract given prefix; prefix run once, its KV cache reused."""
        pre = model(to_dev([prefix]), use_cache=True)
        first = torch.log_softmax(pre.logits[0, -1].float(), -1)  # predicts abstract token 0
        res = [None] * len(abstracts)
        by_len = sorted(range(len(abstracts)), key=lambda k: len(abstracts[k]))
        s = 0
        while s < len(by_len):
            ks = by_len[s:s + state["chunk"]]
            try:
                L = max(len(abstracts[k]) for k in ks)
                batch = torch.zeros(len(ks), L, dtype=torch.long, device=device)
                for b, k in enumerate(ks):
                    batch[b, :len(abstracts[k])] = to_dev(abstracts[k])
                cache = copy.deepcopy(pre.past_key_values)
                cache.batch_repeat_interleave(len(ks))
                lg = model(input_ids=batch, past_key_values=cache, use_cache=True).logits.float()
                for b, k in enumerate(ks):
                    a = abstracts[k]
                    tok_nll = torch.empty(len(a), device=device)
                    tok_nll[0] = -first[a[0]]
                    if len(a) > 1:
                        tok_nll[1:] = torch.nn.functional.cross_entropy(lg[b, :len(a) - 1], to_dev(a[1:]), reduction="none")
                    res[k] = tok_nll.cpu()
                del lg, cache
            except torch.cuda.OutOfMemoryError:
                cache = lg = None
                torch.cuda.empty_cache()
                if state["chunk"] == 1:
                    raise
                state["chunk"] //= 2
                state["oom_events"] += 1
                print(f"  CUDA out of memory: abstract batch -> {state['chunk']}", flush=True)
                continue
            s += len(ks)
        return res

    def mean_nll_many(prefix, abstracts):
        return [float(t.mean()) for t in nll_many(prefix, abstracts)]

    def copied_flags(a, idea_words):
        """Per abstract token: 1 if its word appears in the idea, 0 if not, -1 if it is not part of a word."""
        text, offsets, word_at = abs_text[a]
        flags = []
        for s, e in offsets:
            sub = text[s:e]
            p = s + len(sub) - len(sub.lstrip())
            w = word_at.get(p) if p < e else None
            flags.append(-1 if w is None else int(w in idea_words))
        return flags

    @torch.inference_mode()
    def naive_nll(prefix, a):
        ids = to_dev([prefix + a])
        nll = torch.nn.functional.cross_entropy(model(ids).logits[0, :-1].float(), ids[0, 1:], reduction="none")
        return float(nll[len(prefix) - 1:].mean())

    # --- startup check: cached path == naive path ---
    i0 = order[0][2]
    probe_prefix = bos + enc(idea_text(ideas[i0])) + sep
    probe = [abstract_ids(int(a)) for a in top_m[0][:3]]
    for a, c in zip(probe, mean_nll_many(probe_prefix, probe)):
        assert abs(naive_nll(probe_prefix, a) - c) < 2e-3, "KV-cache scoring disagrees with naive scoring"
    print("startup check passed: cached and naive NLL agree", flush=True)

    # --- resume ---
    done, base_cache = set(), {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done.add(rec["idx"])
            for a, d in rec["nll"].items():
                base_cache[int(a)] = d["base"]
    print(f"{len(done)} ideas already scored; base NLL cached for {len(base_cache)} abstracts", flush=True)
    out.parent.mkdir(exist_ok=True)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    scored = 0
    for n, ((cell, rank, i), em, et) in enumerate(zip(order, top_m, top_t)):
        if i in done:
            continue
        if limit is not None and scored >= limit:
            break
        scored += 1
        t0 = time.perf_counter()
        r = ideas[i]
        rng = random.Random(f"{SEED}:{i}")  # per-idea draws, independent of run size
        real = enc(idea_text(r))
        words = idea_text(r).split()
        rng.shuffle(words)
        shuffled = enc(" ".join(words))[:len(real)]
        topic = enc(", ".join(keywords[i]))
        fallback = False
        for _ in range(2000):
            j = rng.randrange(len(ideas))
            if j != i and idea_tok_len[j] >= len(real):
                break
        else:
            fallback = True
            j = max((k for k in range(len(ideas)) if k != i), key=lambda k: idea_tok_len[k])
        other = enc(idea_text(ideas[j]))
        prefixes = {"real": real, "topic_only": topic, "shuffled": shuffled,
                    "random": other[:len(real)], "random_short": other[:len(topic)]}

        union = sorted({int(a) for a in em} | {int(a) for a in et})
        ids = {a: abstract_ids(a) for a in union}
        missing = [a for a in union if a not in base_cache]
        if missing:
            for a, v in zip(missing, mean_nll_many(bos + sep, [ids[a] for a in missing])):
                base_cache[a] = v
        nll = {a: {"base": base_cache[a]} for a in union}
        tokens = {a: {} for a in union}  # token-level NLL for real and topic_only, for the copied-token analysis
        idea_words = set(re.findall(r"[A-Za-z0-9]+", idea_text(r).lower()))
        for c in CONDS:
            per_tok = nll_many(bos + prefixes[c] + sep, [ids[a] for a in union])
            for a, t in zip(union, per_tok):
                nll[a][c] = float(t.mean())
                if c in ("real", "topic_only"):
                    tokens[a][c] = [round(float(x), 4) for x in t]
        for a in union:
            tokens[a]["copied"] = copied_flags(a, idea_words)
        assert all(np.isfinite(v) for d in nll.values() for v in d.values()), f"non-finite NLL for idea {i}"

        rec = {"idx": i, "cell": cell, "rank": rank, "label": r["novelty_score"],
               "venue_year": int(r["venueid"].split("/")[1]), "source": r["source"],
               "tok_len": {c: len(p) for c, p in prefixes.items()}, "random_fallback": fallback,
               "n_excluded": int(excluded[n].sum()), "E_minilm": [int(a) for a in em], "E_tfidf": [int(a) for a in et],
               "sim_minilm": [float(S[n, a]) for a in em], "sim_tfidf": [float(S_t[n, a]) for a in et],
               "nll": {str(a): d for a, d in nll.items()}, "tok_nll": {str(a): d for a, d in tokens.items()},
               "seconds": time.perf_counter() - t0}
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{n + 1:3d}/{len(order)}] idea {i:4d} {cell:9s} abstracts {len(union):2d} "
              f"tok real={len(real)} topic={len(topic)} {rec['seconds']:5.1f}s "
              f"elapsed {(time.time() - t_start) / 60:5.1f} min", flush=True)
    meta = {"model": f"pythia-{model_name}", "revision": Path(path).name, "dtype": dtype, "device": device,
            "torch": torch.__version__, "ideas_scored_this_run": scored, "final_abstract_batch": state["chunk"],
            "oom_events": state["oom_events"], "wall_minutes": (time.time() - t_start) / 60}
    if device == "cuda":
        meta["gpu"] = torch.cuda.get_device_name(0)
        meta["peak_vram_allocated_mib"] = torch.cuda.max_memory_allocated() / 2 ** 20
        meta["peak_vram_reserved_mib"] = torch.cuda.max_memory_reserved() / 2 ** 20
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"done in {meta['wall_minutes']:.1f} min; {meta}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("per_cell", type=int)
    ap.add_argument("--model", default="160m", choices=list(MODELS))
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16"])
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    main(a.per_cell, a.model, a.device, a.dtype, a.chunk, a.out, a.limit)

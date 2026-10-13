"""Embed train ideas and ICLR 2024 abstracts (MiniLM-L6-v2) and report the similarity distribution.

Purpose: choose a paraphrase threshold together. Train split only. Idea text = objective + problem +
approach (no labels). No threshold is applied here; this only describes the distribution.
"""
import json
import random
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
TRAIN = Path(r"D:\RINoBench\data\final_benchmark_dataset\train.json")  # test.json is never opened
SUBS = ROOT / "data" / "iclr2024_submissions.json"
MODEL = (r"D:\interestingness\hf_cache\models--sentence-transformers--all-MiniLM-L6-v2\snapshots"
         r"\1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
SEED, K, MAX_LEN, BAND = 0, 20, 512, 0.05
SHORT = {"ICLR.cc/2024/Conference": "accepted", "ICLR.cc/2024/Conference/Rejected_Submission": "rejected",
         "ICLR.cc/2024/Conference/Withdrawn_Submission": "withdrawn",
         "ICLR.cc/2024/Conference/Desk_Rejected_Submission": "desk_rejected"}

lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def idea_text(r):
    i = r["research_idea"]
    return " ".join([i["objective"], i["problem_statement"], i["solution_approach"]])


def main():
    t0 = time.time()
    random.seed(SEED)
    np.random.seed(SEED)
    ideas = json.loads(TRAIN.read_text(encoding="utf-8"))
    subs = json.loads(SUBS.read_text(encoding="utf-8"))
    model = SentenceTransformer(MODEL, device="cpu")
    model.max_seq_length = MAX_LEN
    enc = lambda texts: model.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True,
                                     show_progress_bar=False)
    E_idea = enc([idea_text(r) for r in ideas])
    E_abs = enc([s["abstract"] for s in subs])
    np.save(ROOT / "data" / "emb_train_ideas.npy", E_idea)
    np.save(ROOT / "data" / "emb_iclr2024_abstracts.npy", E_abs)

    S = E_idea @ E_abs.T  # cosine (embeddings are unit norm)
    top = np.argsort(-S, axis=1)[:, :K]
    top_sim = np.take_along_axis(S, top, axis=1)  # sorted descending
    say(f"model all-MiniLM-L6-v2 (max_seq_length {MAX_LEN}), {len(ideas)} train ideas x {len(subs)} ICLR 2024 abstracts, "
        f"embedding+similarity {time.time() - t0:.0f}s on CPU")
    tok_len = model.tokenizer(idea_text(ideas[0]))["input_ids"]
    say(f"(idea 0 is {len(tok_len)} word-pieces; ideas longer than {MAX_LEN} are truncated)")

    pct = [0, 5, 25, 50, 75, 95, 100]
    say("\nPer-idea cosine similarity, percentiles across the 1,104 ideas")
    say(f"{'':28}" + "".join(f"{'p' + str(p):>8}" for p in pct))
    for name, v in [("top-1", top_sim[:, 0]), ("rank-5", top_sim[:, 4]), ("rank-20", top_sim[:, K - 1]),
                    ("mean of top-20", top_sim.mean(1))]:
        say(f"{name:28}" + "".join(f"{np.percentile(v, p):8.3f}" for p in pct))

    say("\nHistogram of top-1 similarity per idea (bin width 0.05)")
    edges = np.arange(np.floor(top_sim[:, 0].min() / BAND) * BAND, 1.0 + BAND, BAND)
    h, _ = np.histogram(top_sim[:, 0], bins=edges)
    for lo, c in zip(edges[:-1], h):
        if c:
            say(f"  {lo:.2f}-{lo + BAND:.2f} {c:5d} {'#' * int(round(60 * c / h.max()))}")

    say("\nIf a threshold t drops every 2024 abstract with cosine > t (over all 7,404, not only the top 20):")
    say(f"{'t':>6} {'ideas losing >=1':>18} {'mean dropped/idea':>19} {'max dropped':>12}")
    for t in (0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9):
        n_over = (S > t).sum(1)
        say(f"{t:6.2f} {int((n_over > 0).sum()):10d} ({(n_over > 0).mean():5.1%}) {n_over.mean():12.2f} {int(n_over.max()):12d}")

    venue = np.array([SHORT.get(s["venueid"], "other") for s in subs])
    nb_venue = venue[top]
    say("\nVenue mix: all 2024 abstracts vs the top-20 neighbours of the train ideas")
    for v in ("accepted", "rejected", "withdrawn", "desk_rejected"):
        say(f"  {v:14} all={np.mean(venue == v):6.1%}  top-20 neighbours={np.mean(nb_venue == v):6.1%}")

    say("\nExamples per band (pooled top-20 pairs; 2 random pairs per band; idea shown by its objective)")
    pairs = [(i, top[i, k], top_sim[i, k]) for i in range(len(ideas)) for k in range(K)]
    sims = np.array([p[2] for p in pairs])
    rng = random.Random(SEED)
    lo_edge = np.floor(sims.min() / BAND) * BAND
    bands = np.arange(np.round((np.ceil(sims.max() / BAND) * BAND), 2), lo_edge - 1e-9, -BAND)
    for hi in bands:
        lo = hi - BAND
        idx = [n for n, s in enumerate(sims) if lo <= s < hi or (hi >= 1 and s >= lo)]
        if not idx:
            continue
        say(f"\n  band {lo:.2f}-{hi:.2f}: {len(idx)} pairs ({len(idx) / len(pairs):.1%} of all top-20 pairs)")
        for n in rng.sample(idx, min(2, len(idx))):
            i, j, s = pairs[n]
            obj = ideas[i]["research_idea"]["objective"]
            say(f"    cos={s:.3f} [{venue[j]}] 2024 title: {subs[j]['title']}")
            say(f"      idea ({ideas[i]['venueid'].split('/')[1]}, {ideas[i]['source'].split('=')[-1]}): "
                f"{obj[:170]}{'...' if len(obj) > 170 else ''}")

    # --- TF-IDF cross-check (MiniLM stays the selection method) ---
    say("\n=== TF-IDF cross-check: fit on 2024 abstracts + 1,104 train ideas, english stop words, "
        "unigrams+bigrams, sublinear tf ===")
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    vec.fit([s["abstract"] for s in subs] + [idea_text(r) for r in ideas])
    T_idea, T_abs = vec.transform([idea_text(r) for r in ideas]), vec.transform([s["abstract"] for s in subs])
    S_tf = (T_idea @ T_abs.T).toarray()  # rows are L2-normalised, so the dot product is the cosine
    top_tf = np.argsort(-S_tf, axis=1)[:, :K]
    shared = np.array([len(set(top[i]) & set(top_tf[i])) for i in range(len(ideas))])
    say(f"vocabulary {len(vec.vocabulary_):,} terms")
    say(f"top-20 overlap with MiniLM per idea: mean {shared.mean():.2f} / 20, median {np.median(shared):.0f}, "
        f"p5 {np.percentile(shared, 5):.0f}, p95 {np.percentile(shared, 95):.0f}, min {shared.min()}, max {shared.max()}")
    say("distribution of shared count (ideas per value):")
    for c in range(0, K + 1):
        n = int((shared == c).sum())
        if n:
            say(f"  {c:2d} shared: {n:4d} {'#' * int(round(50 * n / np.bincount(shared).max()))}")
    say(f"ideas with 0 shared: {int((shared == 0).sum())}; with <=2 shared: {int((shared <= 2).sum())}")
    say("\n5 ideas where the methods disagree most (fewest shared; ties broken by idea index)")
    for i in np.lexsort((np.arange(len(ideas)), shared))[:5]:
        r = ideas[i]
        say(f"\n  idea {i} ({r['venueid'].split('/')[1]}, {r['source'].split('=')[-1]}), shared {shared[i]}/20")
        say(f"    objective: {r['research_idea']['objective'][:200]}")
        for name, ids, sim in (("MiniLM", top[i], S[i]), ("TF-IDF", top_tf[i], S_tf[i])):
            for j in ids[:3]:
                say(f"    {name:7} cos={sim[j]:.3f} [{venue[j]}] {subs[j]['title']}")

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "similarity_report.txt").write_text("\n".join(lines), encoding="utf-8")
    say(f"\nwrote results/similarity_report.txt; total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

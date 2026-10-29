"""Analysis of the post hoc random_full control (log.md 2026-10-29). Pairs, per idea, the existing real / topic_only / random_short
files in results/partB/ with the random_full files in results/partB_randomfull/ (same abstracts, same scorer, same masks).

Gain = V_before - V_after_k per token (nats; negative = the update hurt). Idea-level value = mean over the idea's E abstracts of the
mean over the tier's non-copied tokens (T0, T2@0.70 as defined in exp3_partB_analysis.py; duplicated here and cross-checked against
results/exp3_partB.txt). D = gain(real) - gain(random_full), paired per idea; 95% bootstrap CI over ideas (1,000 resamples, seed 0).
Declared readings (written before any run): CI includes 0 -> the score mostly measures generic disruption; D > 0 (real hurts less) ->
a small idea effect under the damage; D < 0 (real hurts more) -> in-field text disrupts more than unrelated text.
Refuses to run until every idea has a random_full file. --standin random_short tests the code path on results/partB only (random_short
plays the role of random_full) and prints only the reproduction cross-check.
Usage (CPU venv): python exp3_partB_randomfull_analysis.py [--standin random_short]
"""
import argparse
import bisect
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp3_partB_analysis as A  # noqa: E402
from exp3_partB import E_FILE, ROOT, TRAIN, idea_text, read_idea  # noqa: E402

DIR_B, DIR_RF = ROOT / "results" / "partB", ROOT / "results" / "partB_randomfull"
TIERS = ["T0", "T2@0.70"]
KS = [1, 2, 4, 8]
CONDS = ["real", "topic_only", "random_short", "random_full"]
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def masks_for(a, d, text, idea_words, stems, a_spans, a_emb, i_emb):
    word_at = {}
    for m in re.finditer(r"[A-Za-z0-9]+", text):
        for c in range(m.start(), m.end()):
            word_at[c] = m.group().lower()
    words, starts = [], []
    for s, e in d["off"]:
        sub = text[s:e]
        p = s + len(sub) - len(sub.lstrip())
        words.append(word_at.get(p) if p < e else None)
        starts.append(p)
    t0 = np.array([A.keep_word(w) and w not in idea_words for w in words])
    t1 = t0 & np.array([A.keep_word(w) and A.stem(w) not in stems for w in words])
    smax = (a_emb[a] @ i_emb.T).max(1)
    sstart = [s for s, _ in a_spans[a]]
    sid = np.array([max(bisect.bisect_right(sstart, p) - 1, 0) for p in starts])
    return {"T0": t0, "T2@0.70": t1 & (smax[sid] < 0.70)}


def process(i, ideas, subs, E, a_spans, a_emb, i_emb, standin):
    h1, abs1 = read_idea(DIR_B / f"{i:04d}.jsonl.gz")
    amap1 = {d["a"]: d for d in abs1}
    if standin:
        amap2, worst = amap1, 0.0
    else:
        h2, abs2 = read_idea(DIR_RF / f"{i:04d}.jsonl.gz")
        amap2 = {d["a"]: d for d in abs2}
        assert h1["union"] == h2["union"], f"abstract sets differ for idea {i}"
        worst = max(float(np.abs(amap1[a]["base"] - amap2[a]["base"]).max()) for a in amap1)
    idea_words = set(re.findall(r"[A-Za-z0-9]+", idea_text(ideas[i]).lower()))
    stems = {A.stem(w) for w in idea_words if A.keep_word(w)}
    masks = {a: masks_for(a, amap1[a], subs[a]["abstract"], idea_words, stems, a_spans, a_emb, i_emb[i]) for a in amap1}
    out = {}
    for which in ("minilm", "tfidf"):
        for tier in TIERS:
            for k in KS:
                comp = []
                for a in E["%d" % i]["E_" + which]:
                    m = masks[a][tier]
                    if m.any():
                        b = amap1[a]["base"]
                        g = [(b - amap1[a]["nll"][c][k])[m].mean() for c in CONDS[:3]]
                        g.append((b - amap2[a]["nll"][standin or "random_full"][k])[m].mean())
                        comp.append(g)
                out[(which, tier, k)] = np.mean(comp, axis=0) if comp else np.full(4, np.nan)
    return out, worst


def reading(ci):
    if ci[1] <= 0 <= ci[2]:
        return "CI includes 0 -> the score mostly measures generic disruption"
    return ("D > 0 (real hurts less) -> a small idea effect under the damage" if ci[1] > 0
            else "D < 0 (real hurts more) -> in-field text disrupts more than unrelated text")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--standin", default=None)
    a = ap.parse_args()
    ideas = json.loads(TRAIN.read_text(encoding="utf-8"))  # train split only
    subs = json.loads((ROOT / "data" / "iclr2024_submissions.json").read_text(encoding="utf-8"))
    E = json.loads(E_FILE.read_text(encoding="utf-8"))
    mb = json.loads((DIR_B / "manifest.json").read_text(encoding="utf-8"))
    ids = mb["idea_ids"]
    if not a.standin:
        miss = [i for i in ids if not (DIR_RF / f"{i:04d}.jsonl.gz").exists()]
        if miss:
            sys.exit(f"REFUSING: {len(miss)} of {len(ids)} random_full ideas are not done yet (no peeking before the run is complete)")
        mr = json.loads((DIR_RF / "manifest.json").read_text(encoding="utf-8"))
        diff = sorted(k for k in set(mb) | set(mr) if k not in {"conditions", "control", "wrapper_sha256", "git_commit", "created"}
                      and mb.get(k) != mr.get(k))
        assert not diff, f"manifests differ in {diff}"
    need = {x for i in ids for x in E[str(i)]["E_minilm"] + E[str(i)]["E_tfidf"]}
    a_spans, a_emb, i_emb = A.sentence_embeddings(ideas, subs, sorted(need), ids)
    res, worst = {}, 0.0
    for n, i in enumerate(ids):
        res[i], w = process(i, ideas, subs, E, a_spans, a_emb, i_emb, a.standin)
        worst = max(worst, w)
        if (n + 1) % 100 == 0:
            print(f"  processed {n + 1}/{len(ids)}", flush=True)
    y = np.array([ideas[i]["novelty_score"] >= 4 for i in ids])
    G = lambda which, tier, k: np.array([res[i][(which, tier, k)] for i in ids])  # (n, 4): real, topic, random_short, random_full

    # cross-check against the committed Part B output (T0 and T2@0.70, MiniLM, k=4, real - topic_only)
    ref = {"T0": (-0.0282, 0.482), "T2@0.70": (-0.0320, 0.479)}
    ok = True
    for tier, (mean_ref, auc_ref) in ref.items():
        g = G("minilm", tier, 4)
        m, au = np.nanmean(g[:, 0] - g[:, 1]), A.auc(y, g[:, 0] - g[:, 1])[0]
        ok &= abs(m - mean_ref) < 6e-4 and abs(au - auc_ref) < 6e-4
        say(f"cross-check {tier}, MiniLM, k=4, real - topic_only: mean {m:+.4f} (exp3_partB.txt {mean_ref:+.4f}), "
            f"AUROC {au:.3f} (exp3_partB.txt {auc_ref:.3f})")
    say(f"cross-check {'PASS' if ok else 'FAIL'}; V_before differs between the two sets of files by at most {worst:.1e} nats")
    if a.standin:
        print(f"standin run ({a.standin}) finished; nothing else printed")
        return
    assert ok, "duplicated mask logic does not reproduce exp3_partB.txt"
    A.N_INTERVALS["n"] = 0  # the cross-check intervals are not part of the control's analysis

    say(f"\nRandom_full post hoc control, {len(ids)} low/high train ideas (low {int((~y).sum())}, high {int(y.sum())}); "
        "gain = V_before - V_after (nats/token, negative = the update hurt).")
    for which, label in (("minilm", "MiniLM E (primary)"), ("tfidf", "TF-IDF E (robustness)")):
        for tier in TIERS:
            say(f"\n== {label}, tier {tier} ==")
            say(f"{'k':>2} {'real':>26} {'topic_only':>26} {'random_short':>26} {'random_full':>26}")
            for k in KS:
                g = G(which, tier, k)
                mark = "  <-- k=4" if k == 4 else ""
                say(f"{k:>2} " + " ".join(f"{A.fm(A.mean_ci(g[:, c])):>26}" for c in range(4)) + mark)
            say("   paired D = gain(real) - gain(random_full):")
            for k in KS:
                g = G(which, tier, k)
                D = g[:, 0] - g[:, 3]
                ci = A.mean_ci(D)
                share = np.nanmean(g[:, 3]) / np.nanmean(g[:, 0])
                primary = "  [PRIMARY CELL]" if (which, tier, k) == ("minilm", "T2@0.70", 4) else ""
                say(f"   k={k}: D {A.fm(ci)}; random_full gain is {share:.0%} of real's -> {reading(ci)}{primary}")
            say("   secondary: AUROC low vs high of (real - random_full): " + "; ".join(
                f"k={k} {A.fmt(A.auc(y, G(which, tier, k)[:, 0] - G(which, tier, k)[:, 3]))}" for k in KS))
    g = G("minilm", "T2@0.70", 4)
    D = g[:, 0] - g[:, 3]
    ci = A.mean_ci(D)
    sec = A.auc(y, D)
    say(f"\nPRIMARY CELL (MiniLM E, T2@0.70, k=4): D = {A.fm(ci)} -> {reading(ci)}. Secondary: AUROC of (real - random_full) {A.fmt(sec)}.")
    say(f"Intervals examined (AUROC and bootstrap CIs, no multiplicity correction): {A.N_INTERVALS['n']}.")
    (ROOT / "results" / "exp3_randomfull.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote results/exp3_randomfull.txt")


if __name__ == "__main__":
    main()

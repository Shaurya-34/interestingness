"""Report for the frozen-choices run, from results/scored_ideas.jsonl (see plan.md, "Frozen choices").

Usage: python report_scores.py PER_CELL   (25 -> first 100 ideas, 75 -> first 300)
Score of an idea under condition c = mean over its E abstracts of NLL(base) - NLL(c). Primary = real - topic_only.
AUROC: low (1-2) vs high (4-5), high is the positive class, so AUROC > 0.5 means a higher score goes with a
higher label. 95% CIs are percentile bootstrap over ideas, 1,000 resamples, seed 0.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
TRAIN = Path(r"D:\RINoBench\data\final_benchmark_dataset\train.json")  # test.json is never opened
CONDS = ["real", "topic_only", "shuffled", "random", "random_short"]
BAR = 0.63
ACCEPTED = "ICLR.cc/2024/Conference"
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def auroc(y_high, s):
    return roc_auc_score(y_high, s)


def auroc_ci(y_high, s, n_boot=1000, seed=0):
    y_high, s = np.asarray(y_high), np.asarray(s)
    rng = np.random.default_rng(seed)
    aucs = []
    while len(aucs) < n_boot:
        i = rng.integers(0, len(y_high), len(y_high))
        if y_high[i].min() != y_high[i].max():
            aucs.append(roc_auc_score(y_high[i], s[i]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return auroc(y_high, s), lo, hi


def fmt(t):
    a, lo, hi = t
    return f"{a:.3f} [{lo:.3f}, {hi:.3f}]"


def idea_scores(rec, which, keep=None):
    """dict cond -> score, plus 'primary', using E_minilm or E_tfidf (optionally only abstracts in `keep`)."""
    ids = [a for a in rec[f"E_{which}"] if keep is None or a in keep]
    if not ids:
        return None
    d = rec["nll"]
    out = {c: float(np.mean([d[str(a)]["base"] - d[str(a)][c] for a in ids])) for c in CONDS}
    out["primary"] = out["real"] - out["topic_only"]
    out["n_abstracts"] = len(ids)
    return out


def content_words(text):
    """Lowercased alphanumeric words minus English stop words and pure numbers (same word regex as score_ideas)."""
    return {w for w in re.findall(r"[A-Za-z0-9]+", text.lower()) if w not in ENGLISH_STOP_WORDS and not w.isdigit()}


def per_abstract_report(recs, subs, ideas, y):
    """Per (idea, abstract) saving by E membership, and its Spearman correlation with word overlap."""
    rows = []
    for r in recs:
        idea_words = content_words(" ".join([ideas[r["idx"]]["research_idea"][f] for f in
                                              ("objective", "problem_statement", "solution_approach")]))
        in_m, in_t = set(r["E_minilm"]), set(r["E_tfidf"])
        for a in in_m | in_t:
            d = r["nll"][str(a)]
            words = content_words(subs[a]["abstract"])
            rows.append({"idx": r["idx"], "group": "both" if a in in_m and a in in_t else
                         "minilm_only" if a in in_m else "tfidf_only",
                         "real_saving": d["base"] - d["real"], "topic_saving": d["base"] - d["topic_only"],
                         "primary": d["topic_only"] - d["real"],
                         "overlap": len(words & idea_words) / max(len(words), 1)})
    g = lambda k, sel=None: np.array([x[k] for x in rows if sel is None or x["group"] == sel])
    say("\n==== per-abstract saving (nats/token) by E membership ====")
    say(f"{'group':13}{'pairs':>7}{'real':>9}{'topic_only':>12}{'real-topic':>12}{'overlap':>9}")
    for sel in ("both", "minilm_only", "tfidf_only", None):
        n = len(g("primary", sel))
        say(f"{(sel or 'all'):13}{n:7d}{g('real_saving', sel).mean():+9.4f}{g('topic_saving', sel).mean():+12.4f}"
            f"{g('primary', sel).mean():+12.4f}{g('overlap', sel).mean():9.3f}")
    say("Spearman of per-abstract saving with word overlap (fraction of the abstract's unique content words "
        "found in the idea):")
    out = {}
    for sel in (None, "both", "minilm_only", "tfidf_only"):
        for k in ("real_saving", "primary"):
            rho, p = spearmanr(g("overlap", sel), g(k, sel))
            out[f"{sel or 'all'}_{k}"] = [float(rho), float(p)]
            say(f"  {(sel or 'all'):12} {k:12} rho={rho:+.3f} (p={p:.3g}, n={len(g(k, sel))})")
    per_idea = []
    for i in {x["idx"] for x in rows}:
        sub = [x for x in rows if x["idx"] == i]
        if len(sub) >= 5:
            per_idea.append(spearmanr([x["overlap"] for x in sub], [x["real_saving"] for x in sub])[0])
    say(f"  within-idea Spearman(real saving, overlap): mean {np.nanmean(per_idea):+.3f}, "
        f"median {np.nanmedian(per_idea):+.3f} over {len(per_idea)} ideas (pooled pairs are not independent)")
    return out


def token_report(recs, y):
    """Primary score on abstract tokens whose word is / is not in the idea, using the saved token-level NLLs."""
    say("\n==== primary score by token type (real - topic_only per token) ====")
    counts = {0: 0, 1: 0, -1: 0}
    bad = 0
    for r in recs:
        for a, t in r["tok_nll"].items():
            for f in t["copied"]:
                counts[f] += 1
            bad += abs(np.mean(t["real"]) - r["nll"][a]["real"]) > 2e-3
    tot = sum(counts.values())
    say(f"abstract tokens: not in idea {counts[0] / tot:.1%}, copied (word in idea) {counts[1] / tot:.1%}, "
        f"not a word {counts[-1] / tot:.1%}; token-level means disagree with stored means for {bad} abstracts")
    out = {}
    for which in ("minilm", "tfidf"):
        for label, flag in (("non-copied tokens (word NOT in idea)", 0), ("copied tokens (word in idea)", 1)):
            vals, ns = [], []
            for r in recs:
                per_abs = []
                for a in r[f"E_{which}"]:
                    t = r["tok_nll"][str(a)]
                    m = np.array(t["copied"]) == flag
                    if m.any():
                        per_abs.append(np.mean((np.array(t["topic_only"]) - np.array(t["real"]))[m]))
                vals.append(np.mean(per_abs))
                ns.append(len(per_abs))
            vals = np.array(vals)
            ci = auroc_ci(y, vals)
            out[f"{which}_{'noncopied' if flag == 0 else 'copied'}"] = list(map(float, ci))
            say(f"E={which:7} {label:38} mean low {vals[~y].mean():+.4f} high {vals[y].mean():+.4f} "
                f"AUROC {fmt(ci)} ({np.mean(ns):.1f} abstracts/idea)")
    return out


def nc_scores(rec, which, keep=None):
    """real - topic_only per token, over abstract tokens whose word is NOT in the idea (flag 0); mean over the
    idea's E abstracts (optionally only those in `keep`). None if no abstract has such a token."""
    per_abs = []
    for a in rec[f"E_{which}"]:
        if keep is not None and a not in keep:
            continue
        t = rec["tok_nll"][str(a)]
        m = np.array(t["copied"]) == 0
        if m.any():
            per_abs.append(np.mean((np.array(t["topic_only"]) - np.array(t["real"]))[m]))
    return float(np.mean(per_abs)) if per_abs else None


def main(per_cell, path=None, tag="", model_label="Pythia-160M r50f5173d", device_label="CPU", preamble=None):
    if preamble:  # e.g. the GPU-vs-CPU parity check, shown at the very top of the report
        for line in Path(preamble).read_text(encoding="utf-8").splitlines():
            say(line)
        say()
    path = Path(path) if path else ROOT / "results" / "scored_ideas.jsonl"
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    recs = [r for r in recs if r["rank"] < per_cell]
    subs = json.loads((ROOT / "data" / "iclr2024_submissions.json").read_text(encoding="utf-8"))
    accepted = {i for i, s in enumerate(subs) if s["venueid"] == ACCEPTED}
    not_accepted = set(range(len(subs))) - accepted
    y = np.array([r["label"] >= 4 for r in recs])
    n = len(recs)

    say(f"REPORT: {n} ideas ({per_cell} per cell), train only, {model_label}, threshold 0.80")
    say("\n-- integrity --")
    cells = {}
    for r in recs:
        cells[r["cell"]] = cells.get(r["cell"], 0) + 1
    say(f"ideas per cell: {cells}; low={int((~y).sum())} high={int(y.sum())}")
    say(f"|E_minilm|=20 for all: {all(len(r['E_minilm']) == 20 for r in recs)}; "
        f"|E_tfidf|=20 for all: {all(len(r['E_tfidf']) == 20 for r in recs)}")
    finite = all(np.isfinite(v) for r in recs for d in r["nll"].values() for v in d.values())
    say(f"all NLLs finite: {finite}")
    tl = {c: np.array([r["tok_len"][c] for r in recs]) for c in CONDS}
    say(f"prefix tokens (median / min / max): " + ", ".join(
        f"{c} {int(np.median(tl[c]))}/{tl[c].min()}/{tl[c].max()}" for c in CONDS))
    say(f"random prefix length != real: {int((tl['random'] != tl['real']).sum())} ideas; "
        f"shuffled != real: {int((tl['shuffled'] != tl['real']).sum())}; "
        f"random_short != topic_only: {int((tl['random_short'] != tl['topic_only']).sum())}; "
        f"random fallback used: {sum(r['random_fallback'] for r in recs)}")
    shared = [len(set(r["E_minilm"]) & set(r["E_tfidf"])) for r in recs]
    say(f"E overlap (shared of 20): mean {np.mean(shared):.1f}, min {min(shared)}, max {max(shared)}; "
        f"abstracts excluded by threshold: {sum(r['n_excluded'] for r in recs)} pairs over "
        f"{sum(r['n_excluded'] > 0 for r in recs)} ideas")

    cov_m = np.array([np.mean(r["sim_minilm"]) for r in recs])
    cov_t = np.array([np.mean(r["sim_tfidf"]) for r in recs])
    say("\n-- covariates (AUROC low vs high) --")
    say(f"mean top-20 MiniLM similarity: {fmt(auroc_ci(y, cov_m))} (median {np.median(cov_m):.3f})")
    say(f"mean top-20 TF-IDF similarity: {fmt(auroc_ci(y, cov_t))} (median {np.median(cov_t):.3f})")
    length = np.array([r["tok_len"]["real"] for r in recs])
    say(f"idea length in tokens: AUROC {fmt(auroc_ci(y, length))}, median {int(np.median(length))}")

    summary = {"n": n}
    verdicts = {}
    for which, name in (("minilm", "PRIMARY E = MiniLM top-20"), ("tfidf", "ROBUSTNESS E = TF-IDF top-20")):
        sc = [idea_scores(r, which) for r in recs]
        col = lambda k: np.array([s[k] for s in sc])
        say(f"\n==== {name} ====")
        say("mean score in nats/token (positive = prefix lowered NLL), by group:")
        say(f"{'condition':14}{'low':>9}{'high':>9}{'real>cond':>11}{'AUROC [95% CI]':>26}{'rho(len)':>10}{'p':>7}")
        rows = {}
        for k in CONDS + ["primary"]:
            v = col(k)
            beats = "" if k in ("real", "primary") else f"{np.mean(col('real') > v):.0%}"
            rho, p = spearmanr(length, v)
            rows[k] = auroc_ci(y, v)
            lab = "real-topic_only" if k == "primary" else k
            say(f"{lab:14}{v[~y].mean():+9.4f}{v[y].mean():+9.4f}{beats:>11}{fmt(rows[k]):>26}{rho:+10.3f}{p:7.3f}")
        summary[which] = {k: list(map(float, t)) for k, t in rows.items()}
        a, lo, hi = rows["primary"]
        say(f"PRIMARY AUROC {fmt(rows['primary'])} vs bar {BAR}: point {'above' if a > BAR else 'below'}, "
            f"CI lower bound {'above' if lo > BAR else 'not above'} the bar")

        # drop the bottom 10% of ideas by mean top-20 MiniLM similarity
        k10 = int(0.10 * n)
        keep = np.argsort(cov_m)[k10:]
        t = auroc_ci(y[keep], col("primary")[keep])
        say(f"primary AUROC without the bottom 10% by MiniLM top-20 similarity (drop {k10}, n={len(keep)}): {fmt(t)}")
        summary[which]["primary_without_bottom10"] = list(map(float, t))

        # accepted vs rejected/withdrawn parts of E
        for label, keep_set in (("accepted 2024 only", accepted),
                                ("rejected/withdrawn/desk-rejected 2024 only", not_accepted)):
            part = [(idea_scores(r, which, keep_set), i) for i, r in enumerate(recs)]
            part = [(s, i) for s, i in part if s]
            ys = y[[i for _, i in part]]
            if ys.min() == ys.max():
                say(f"primary, E split {label}: not enough ideas")
                continue
            t = auroc_ci(ys, np.array([s["primary"] for s, _ in part]))
            say(f"primary, E split {label}: n={len(part)} ideas, mean {np.mean([s['n_abstracts'] for s, _ in part]):.1f} "
                f"abstracts/idea, AUROC {fmt(t)}")
            summary[which][f"primary_{label.split()[0]}"] = list(map(float, t))

        # Experiment 2 primary: real - topic_only on NON-copied tokens only
        nc = np.array([nc_scores(r, which) for r in recs])
        t = auroc_ci(y, nc)
        rho, p = spearmanr(length, nc)
        say(f"-- NON-COPIED-token primary (Experiment 2 primary), E={which} --")
        say(f"mean low {nc[~y].mean():+.4f} high {nc[y].mean():+.4f}; AUROC {fmt(t)}; "
            f"Spearman with idea length rho={rho:+.3f} (p={p:.3f})")
        t10 = auroc_ci(y[keep], nc[keep])
        say(f"  without the bottom 10% by MiniLM top-20 similarity (n={len(keep)}): {fmt(t10)}")
        summary[which]["noncopied_primary"] = list(map(float, t))
        summary[which]["noncopied_primary_without_bottom10"] = list(map(float, t10))
        summary[which]["noncopied_means"] = [float(nc[~y].mean()), float(nc[y].mean())]
        for label, keep_set in (("accepted 2024 only", accepted),
                                ("rejected/withdrawn/desk-rejected 2024 only", not_accepted)):
            part = [(nc_scores(r, which, keep_set), i) for i, r in enumerate(recs)]
            part = [(s, i) for s, i in part if s is not None]
            ys = y[[i for _, i in part]]
            ts = auroc_ci(ys, np.array([s for s, _ in part]))
            say(f"  E split {label}: n={len(part)} ideas, AUROC {fmt(ts)}")
            summary[which][f"noncopied_{label.split()[0]}"] = list(map(float, ts))
        verdicts[which] = {"ci_includes_half": bool(t[1] <= 0.5 <= t[2]),
                           "both_means_small": bool(abs(nc[~y].mean()) < 0.01 and abs(nc[y].mean()) < 0.01)}

    say("\n==== Experiment 2 kill criterion and diagnosis (plan.md) ====")
    kill = all(v["ci_includes_half"] for v in verdicts.values())
    say("non-copied primary AUROC 95% CI includes 0.5: " + ", ".join(
        f"{w}={v['ci_includes_half']}" for w, v in verdicts.items()))
    say(f"KILL the in-context measure (CI includes 0.5 under BOTH E's): {kill}")
    say("|non-copied mean| < 0.01 nats/token in both groups: " + ", ".join(
        f"{w}={v['both_means_small']}" for w, v in verdicts.items()) +
        "  (True = copying only; False = uses content but does not track novelty)")
    summary["kill"] = kill
    summary["verdicts"] = verdicts

    ideas = json.loads(TRAIN.read_text(encoding="utf-8"))
    summary["per_abstract_spearman"] = per_abstract_report(recs, subs, ideas, y)
    summary["token_level"] = token_report(recs, y)

    secs = np.array([r["seconds"] for r in recs])
    say(f"\n-- runtime (sum of per-idea compute, {device_label}) --")
    say(f"{secs.sum() / 60:.1f} min for {n} ideas ({secs.mean():.1f} s/idea; base NLL is cached across ideas, so "
        f"early ideas cost more)")
    summary["runtime_minutes"] = float(secs.sum() / 60)
    out = ROOT / "results"
    (out / f"report{tag}_n{n}.txt").write_text("\n".join(lines), encoding="utf-8")
    (out / f"report{tag}_n{n}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    say(f"\nwrote results/report{tag}_n{n}.txt and .json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("per_cell", type=int)
    ap.add_argument("--scores", default=None, help="scored-ideas jsonl (default results/scored_ideas.jsonl)")
    ap.add_argument("--tag", default="", help="suffix for report file names, e.g. _pythia1.4b")
    ap.add_argument("--model-label", default="Pythia-160M r50f5173d")
    ap.add_argument("--device-label", default="CPU")
    ap.add_argument("--preamble", default=None, help="text file to print at the top of the report")
    a = ap.parse_args()
    main(a.per_cell, a.scores, a.tag, a.model_label, a.device_label, a.preamble)

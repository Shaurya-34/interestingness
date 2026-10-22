"""Experiment 3 read-only checks (tokenizer and file reads only; no model is loaded). See plan.md, "Experiment 3".

2a: abstract token lengths (pythia-160m tokenizer) for all 7,404 ICLR 2024 abstracts and for those in any idea's top-20 E.
2b: the stored per-token NLLs (results/scored_ideas*.jsonl) hold real and topic_only NLLs plus the old copied flag, but no
    offsets or text. Abstracts are recovered from data/iclr2024_submissions.json by index and re-tokenized; the old
    copied flag is recomputed and must equal the stored one for every token (alignment check), then the in-context
    primary score (topic_only NLL - real NLL, i.e. real - topic_only saving) is recomputed on T-old / T0 / T1 non-copied
    tokens, and the novelty x similarity 2x2 is run on it. T2 needs sentence embeddings (a model run) and is not done.
Usage: python exp3_readonly_stats.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_scores import auroc_ci, fmt  # noqa: E402
from score_ideas import ABSTRACT_BUDGET, MODELS, ROOT, TRAIN, idea_text  # noqa: E402

try:
    from nltk.stem import PorterStemmer
    stem = PorterStemmer().stem
except ImportError:
    stem = None

OUT = ROOT / "results" / "exp3_readonly_stats.txt"
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def boot_mean_ci(x, n_boot=1000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(m, [2.5, 97.5])
    return x.mean(), lo, hi


def fmt_mean(t):
    return f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"


def keep_word(w):
    return w is not None and w not in ENGLISH_STOP_WORDS and not w.isdigit()


# ---------------------------------------------------------------- data
subs = json.loads((ROOT / "data" / "iclr2024_submissions.json").read_text(encoding="utf-8"))
ideas = json.loads(TRAIN.read_text(encoding="utf-8"))  # train split only
tok = AutoTokenizer.from_pretrained(MODELS["160m"], local_files_only=True)
files = {"160m": ROOT / "results" / "scored_ideas.jsonl", "1.4b": ROOT / "results" / "scored_ideas_pythia1.4b.jsonl"}
recs = {m: [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()] for m, p in files.items()}

# ---------------------------------------------------------------- 2a
say("== 2a. abstract token lengths, pythia-160m tokenizer (no special tokens), budget %d ==" % ABSTRACT_BUDGET)
full_len = np.array([len(tok(s["abstract"], add_special_tokens=False)["input_ids"]) for s in subs])


def len_row(name, idx):
    x = full_len[sorted(idx)]
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    say(f"{name:44} n={len(x):5d}  median {med:5.0f}  IQR [{q1:.0f}, {q3:.0f}]  min {x.min()}  max {x.max()}  "
        f"cut by budget {np.mean(x > ABSTRACT_BUDGET):6.1%}  mean tokens lost {np.mean(np.maximum(x - ABSTRACT_BUDGET, 0)):.1f}")


len_row("all ICLR 2024 abstracts", range(len(subs)))
for n_ideas, rk in (("100 ideas", 25), ("300 ideas", 75)):
    rs = [r for r in recs["160m"] if r["rank"] < rk]
    m = {a for r in rs for a in r["E_minilm"]}
    t = {a for r in rs for a in r["E_tfidf"]}
    len_row(f"E abstracts, MiniLM top-20, {n_ideas}", m)
    len_row(f"E abstracts, TF-IDF top-20, {n_ideas}", t)
    len_row(f"E abstracts, either E, {n_ideas}", m | t)
pairs = [(a, r["rank"] < 25) for r in recs["160m"] for a in r["E_minilm"] + r["E_tfidf"]]
x = full_len[[a for a, _ in pairs]]
say(f"pair-weighted (idea,abstract) over 300 ideas, both E's: n={len(x)}, median {np.median(x):.0f}, "
    f"cut by budget {np.mean(x > ABSTRACT_BUDGET):.1%}")

# ---------------------------------------------------------------- 2b
say("\n== 2b. stored per-token outputs ==")
r0 = recs["160m"][0]
a0 = next(iter(r0["tok_nll"]))
say(f"per-abstract fields stored in tok_nll: {sorted(r0['tok_nll'][a0])}; conditions with per-token NLL: real, topic_only only "
    "(shuffled, random, random_short have abstract-mean NLL only); no token offsets, no text.")
say("Recovery: abstract text from data/iclr2024_submissions.json by index + re-tokenization with the same tokenizer; "
    "checked below that lengths and the stored old copied flags match exactly, token by token.")

abs_cache = {}


def abs_info(a):
    """tokens' word (lowercase [A-Za-z0-9]+ containing the token's first non-space character, else None)."""
    if a not in abs_cache:
        text = subs[a]["abstract"]
        e = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        word_at = {}
        for m in re.finditer(r"[A-Za-z0-9]+", text):
            for c in range(m.start(), m.end()):
                word_at[c] = m.group().lower()
        words = []
        for s, en in e["offset_mapping"][:ABSTRACT_BUDGET]:
            sub = text[s:en]
            p = s + len(sub) - len(sub.lstrip())
            words.append(word_at.get(p) if p < en else None)
        abs_cache[a] = words
    return abs_cache[a]


stem_cache = {}


def stemmed(w):
    if w not in stem_cache:
        stem_cache[w] = stem(w)
    return stem_cache[w]


TIERS = ["T-old", "T0"] + (["T1"] if stem else [])
if not stem:
    say("T1 NOT COMPUTED: Porter stemmer unavailable (nltk not installed in this venv).")

# per (model, rec index, which E, tier): idea score; also pair/token counts for the fraction kept
res = {}
mism = bad_len = n_tok_checked = 0
for model, rs in recs.items():
    for ri, r in enumerate(rs):
        idea_words = set(re.findall(r"[A-Za-z0-9]+", idea_text(ideas[r["idx"]]).lower()))
        content = {w for w in idea_words if keep_word(w)}
        content_st = {stemmed(w) for w in content} if stem else None
        for which in ("minilm", "tfidf"):
            per = {t: [] for t in TIERS}
            kept = {t: 0 for t in TIERS}
            total = 0
            for a in r[f"E_{which}"]:
                td = r["tok_nll"][str(a)]
                words = abs_info(a)
                real, topic = np.array(td["real"]), np.array(td["topic_only"])
                if len(words) != len(real):
                    bad_len += 1
                    continue
                gain = topic - real
                old = np.array([-1 if w is None else int(w in idea_words) for w in words])
                n_tok_checked += len(old)
                mism += int((old != np.array(td["copied"])).sum())
                total += len(old)
                masks = {"T-old": old == 0}
                t0 =np.array([keep_word(w) and w not in idea_words for w in words])
                masks["T0"] = t0
                if stem:
                    masks["T1"] = t0 & np.array([keep_word(w) and stemmed(w) not in content_st for w in words])
                for t in TIERS:
                    kept[t] += int(masks[t].sum())
                    if masks[t].any():
                        per[t].append(gain[masks[t]].mean())
            for t in TIERS:
                res[(model, ri, which, t)] = (float(np.mean(per[t])) if per[t] else None, kept[t], total)
say(f"alignment check over {n_tok_checked} stored tokens (both models): old-flag mismatches {mism}, abstracts with length mismatch {bad_len}")
assert mism == 0 and bad_len == 0, "re-tokenization does not reproduce the stored flags; stopping"

y = {m: np.array([r["label"] >= 4 for r in rs]) for m, rs in recs.items()}
say("\nIn-context primary score = mean over the idea's E abstracts of mean (topic_only NLL - real NLL) over the tier's "
    "non-copied tokens (nats/token; positive = the idea helped more than the topic keywords). Stopwords and pure digits "
    "excluded from both groups in T0/T1; T-old keeps them (old rule, whole-word match, no stemming).")
say("AUROC low vs high (auroc_ci, 1,000 resamples); gain = mean over the 300 ideas, bootstrap 95% CI; kept = share of all "
    "abstract tokens in the idea's E pairs that fall in the tier's non-copied group.")
say(f"\n{'model':5} {'E':7} {'tier':6} {'AUROC [95% CI]':24} {'mean gain [95% CI]':28} {'low':>8} {'high':>8} {'kept':>7} {'ideas w/o score':>16}")
scores = {}
for model in recs:
    for which in ("minilm", "tfidf"):
        for t in TIERS:
            v = [res[(model, i, which, t)] for i in range(len(recs[model]))]
            ok = np.array([s is not None for s, _, _ in v])
            s = np.array([s if s is not None else np.nan for s, _, _ in v])
            scores[(model, which, t)] = s
            yy = y[model][ok]
            ci = auroc_ci(yy, s[ok])
            kept = sum(k for _, k, _ in v) / sum(n for _, _, n in v)
            say(f"{model:5} {which:7} {t:6} {fmt(ci):24} {fmt_mean(boot_mean_ci(s[ok])):28} {s[ok][~yy].mean():+8.4f} {s[ok][yy].mean():+8.4f} "
                f"{kept:7.1%} {int((~ok).sum()):16d}")
say("Reference (report_*_n300): T-old reproduces the stored non-copied primary, 160m 0.515 / 0.518, 1.4b 0.504 / 0.501 (MiniLM / TF-IDF).")

# ---------------------------------------------------------------- 2x2
say("\n== 2b'. novelty x similarity 2x2 on the existing in-context scores (300 ideas, both model sizes) ==")
say("Similarity = median split (within the 300) of mean top-20 MiniLM cosine of E_minilm (sim_minilm); the same split is used "
    "for the TF-IDF-E rows because MiniLM cosines of the TF-IDF E are not stored. Novelty = reviewer score, low 1-2 / high 4-5 "
    "(a stand-in for interestingness). Outcome = in-context primary score on the tier named, NOT the Part B score; T2(0.70) "
    "not available. Contrast = (HN,HS - HN,LS) - (LN,HS - LN,LS), bootstrap over ideas with the cell assignment held fixed, "
    "1,000 resamples, seed 0. OLS: score ~ nov + sim + nov:sim (binary codes).")
rng_seed = 0
for model in recs:
    rs = recs[model]
    sim = np.array([np.mean(r["sim_minilm"]) for r in rs])
    hs = sim > np.median(sim)
    nov = y[model]
    for which in ("minilm", "tfidf"):
        for t in ["T0"] + (["T1"] if stem else []):
            s = scores[(model, which, t)]
            ok = ~np.isnan(s)
            n_cell = {(n, h): int((ok & (nov == n) & (hs == h)).sum()) for n in (0, 1) for h in (0, 1)}

            def cell_means(idx):
                return {(n, h): s[idx][(nov[idx] == n) & (hs[idx] == h)].mean() for n in (0, 1) for h in (0, 1)}

            def contrast(m):
                return (m[(1, 1)] - m[(1, 0)]) - (m[(0, 1)] - m[(0, 0)])

            idx0 = np.where(ok)[0]
            m0 = cell_means(idx0)
            rng = np.random.default_rng(rng_seed)
            boots = []
            nov_lo, nov_hi, sim_eff = [], [], []
            for _ in range(1000):
                b = idx0[rng.integers(0, len(idx0), len(idx0))]
                mb = cell_means(b)
                boots.append(contrast(mb))
                nov_lo.append(mb[(1, 0)] - mb[(0, 0)])
                nov_hi.append(mb[(1, 1)] - mb[(0, 1)])
                sim_eff.append(0.5 * ((mb[(0, 1)] - mb[(0, 0)]) + (mb[(1, 1)] - mb[(1, 0)])))
            ci = lambda v: np.percentile(v, [2.5, 97.5])
            X = np.c_[np.ones(len(idx0)), nov[idx0], hs[idx0], nov[idx0] * hs[idx0]].astype(float)
            beta, *_ = np.linalg.lstsq(X, s[idx0], rcond=None)
            resid = s[idx0] - X @ beta
            se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (resid @ resid) / (len(idx0) - 4))
            p = 2 * stats.t.sf(np.abs(beta / se), len(idx0) - 4)
            nov_eff_lo = m0[(1, 0)] - m0[(0, 0)]
            nov_eff_hi = m0[(1, 1)] - m0[(0, 1)]
            sim_main = 0.5 * ((m0[(0, 1)] - m0[(0, 0)]) + (m0[(1, 1)] - m0[(1, 0)]))
            say(f"\n{model} E={which} outcome={t}: cell n (LN-LS, LN-HS, HN-LS, HN-HS) = "
                f"{n_cell[(0, 0)]}/{n_cell[(0, 1)]}/{n_cell[(1, 0)]}/{n_cell[(1, 1)]}")
            say(f"  cell means  LN-LS {m0[(0, 0)]:+.4f}  LN-HS {m0[(0, 1)]:+.4f}  HN-LS {m0[(1, 0)]:+.4f}  HN-HS {m0[(1, 1)]:+.4f}")
            say(f"  interaction contrast {contrast(m0):+.4f} [{ci(boots)[0]:+.4f}, {ci(boots)[1]:+.4f}]; "
                f"novelty effect in low-sim half {nov_eff_lo:+.4f} [{ci(nov_lo)[0]:+.4f}, {ci(nov_lo)[1]:+.4f}], "
                f"in high-sim half {nov_eff_hi:+.4f} [{ci(nov_hi)[0]:+.4f}, {ci(nov_hi)[1]:+.4f}]; "
                f"similarity effect (avg over novelty) {sim_main:+.4f} [{ci(sim_eff)[0]:+.4f}, {ci(sim_eff)[1]:+.4f}]")
            say("  OLS beta (se, p): " + "; ".join(f"{nm} {b:+.4f} ({s_:.4f}, p={pp:.2f})"
                                                     for nm, b, s_, pp in zip(["const", "nov", "sim", "nov:sim"], beta, se, p)))

OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"\nwrote {OUT}")

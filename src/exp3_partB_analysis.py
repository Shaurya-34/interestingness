"""Experiment 3 Part B analysis: reads the per-idea files written by exp3_partB.py. See plan.md "Experiment 3" and the Part B
amendment in log.md. Refuses to run until EVERY idea in the manifest has a valid file (no peeking during the run), except
--selftest DIR, which only prints label-free checks (tier masks, token fractions) on whatever files exist in DIR.

Per token: gain = V_before - V_after_k (nats, positive = the update helped). Primary = real - topic_only = V_topic_k - V_real_k.
Idea-level score = mean over the idea's E abstracts of the mean over the tier's tokens (abstracts with no kept token skipped).
Tiers (stopwords and pure digits excluded from both groups in T0, T1, T2; same list as report_scores.content_words):
  T-old  old rule: abstract word not in the idea word set (stopwords/digits NOT excluded)
  T0     word (lowercase [A-Za-z0-9]+) not in the idea word set
  T1     T0 and Porter stem (nltk default mode) not among the stems of the idea's content words
  T2     T1 and the token is not inside an abstract sentence whose MiniLM cosine to some idea sentence is >= tau_s (0.60/0.70/0.80)
Sentence splitting (not fixed by the spec): split after . ! ? followed by space and an uppercase letter, digit, ( or [.
Usage (CPU venv): python exp3_partB_analysis.py [--dir results/partB] [--full-dir results/partB_full]
"""
import argparse
import bisect
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from nltk.stem import PorterStemmer
from scipy import stats
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp3_partB import E_FILE, ROOT, TRAIN, idea_text, read_idea  # noqa: E402
from report_scores import auroc_ci, fmt  # noqa: E402

MINILM = (r"D:\interestingness\hf_cache\models--sentence-transformers--all-MiniLM-L6-v2\snapshots"
          r"\1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
TAUS = [0.60, 0.70, 0.80]
TIERS = ["T-old", "T0", "T1"] + [f"T2@{t:.2f}" for t in TAUS]
BUCKETS = [("1-32", 1, 32), ("33-128", 33, 128), ("129-256", 129, 256), (">256", 257, 10 ** 9)]
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
stem = PorterStemmer().stem
lines = []
N_INTERVALS = {"n": 0}


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def keep_word(w):
    return w is not None and w not in ENGLISH_STOP_WORDS and not w.isdigit()


def auc(y, s):
    ok = ~np.isnan(s)
    N_INTERVALS["n"] += 1
    return auroc_ci(y[ok], s[ok])


def mean_ci(x, n_boot=1000, seed=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    N_INTERVALS["n"] += 1
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)]
    return x.mean(), *np.percentile(m, [2.5, 97.5])


def fm(t):
    return f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"


def sent_spans(text):
    cuts = list(SPLIT.finditer(text))
    return list(zip([0] + [m.end() for m in cuts], [m.start() for m in cuts] + [len(text)]))


# ---------------------------------------------------------------- sentence embeddings (cached)
def sentence_embeddings(ideas, subs, abstract_ids, idea_ids):
    cache = ROOT / "data" / "emb_partB_sentences.npz"
    a_spans = {a: sent_spans(subs[a]["abstract"]) for a in abstract_ids}
    i_sents = {}
    for i in idea_ids:
        r = ideas[i]["research_idea"]
        i_sents[i] = [t for f in ("objective", "problem_statement", "solution_approach") for t in
                      (r[f][s:e] for s, e in sent_spans(r[f])) if t.strip()]
    a_texts = [subs[a]["abstract"][s:e] for a in abstract_ids for s, e in a_spans[a]]
    i_texts = [t for i in idea_ids for t in i_sents[i]]
    key = hashlib.sha1(("\n".join(a_texts) + "\x00" + "\n".join(i_texts)).encode("utf-8")).hexdigest()
    if cache.exists() and str(np.load(cache)["key"]) == key:
        z = np.load(cache)
        Ea, Ei = z["Ea"], z["Ei"]
    else:
        st = SentenceTransformer(MINILM, device="cpu")
        st.max_seq_length = 512
        enc = lambda t: st.encode(t, batch_size=128, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        Ea, Ei = enc(a_texts), enc(i_texts)
        np.savez(cache, key=key, Ea=Ea, Ei=Ei)
    a_emb, pos = {}, 0
    for a in abstract_ids:
        n = len(a_spans[a])
        a_emb[a] = Ea[pos:pos + n]
        pos += n
    i_emb, pos = {}, 0
    for i in idea_ids:
        n = len(i_sents[i])
        i_emb[i] = Ei[pos:pos + n]
        pos += n
    return a_spans, a_emb, i_emb


# ---------------------------------------------------------------- per-idea processing
def process_idea(path, i, ideas, subs, E, a_spans, a_emb, i_emb, which_list, k_list):
    """-> dict[(which, tier, k)] = (real_gain, topic_gain, rs_gain) idea means (nan if no token), plus counters."""
    header, absts = read_idea(path)
    amap = {d["a"]: d for d in absts}
    idea_words = set(re.findall(r"[A-Za-z0-9]+", idea_text(ideas[i]).lower()))
    content = {w for w in idea_words if keep_word(w)}
    stems = {stem(w) for w in content}
    masks, npos = {}, {}
    for a, d in amap.items():
        text = subs[a]["abstract"]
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
        kw = np.array([keep_word(w) for w in words])
        t_old = np.array([w is not None and w not in idea_words for w in words])
        t0 = np.array([keep_word(w) and w not in idea_words for w in words])
        t1 = t0 & np.array([keep_word(w) and stem(w) not in stems for w in words])
        smax = (a_emb[a] @ i_emb[i].T).max(1)  # per abstract sentence: max cosine to any idea sentence
        sstart = [s for s, _ in a_spans[a]]
        sid = np.array([max(bisect.bisect_right(sstart, p) - 1, 0) for p in starts])
        mk = {"T-old": t_old, "T0": t0, "T1": t1}
        for tau in TAUS:
            mk[f"T2@{tau:.2f}"] = t1 & (smax[sid] < tau)
        masks[a] = mk
        npos[a] = np.arange(1, len(words) + 1)
    out, kept, total, bucket = {}, {}, {}, {}
    for which in which_list:
        E_list = E[str(i)]["E_" + which]
        total[which] = sum(len(amap[a]["base"]) for a in E_list)
        for tier in TIERS:
            kept[(which, tier)] = sum(int(masks[a][tier].sum()) for a in E_list)
            for k in k_list:
                comp = []
                for a in E_list:
                    d, m = amap[a], masks[a][tier]
                    if m.any():
                        comp.append([(d["base"] - d["nll"][c][k])[m].mean() for c in ("real", "topic_only", "random_short")])
                out[(which, tier, k)] = np.mean(comp, axis=0) if comp else np.full(3, np.nan)
        if 4 in k_list:  # gain by token position (primary score) at k = 4
            for tier in ("T-old", "T0", "T1", "T2@0.70"):
                for name, lo, hi in BUCKETS:
                    v = []
                    for a in E_list:
                        d = amap[a]
                        m = masks[a][tier] & (npos[a] >= lo) & (npos[a] <= hi)
                        if m.any():
                            v.append((d["nll"]["topic_only"][4] - d["nll"]["real"][4])[m].mean())
                    bucket[(which, tier, name)] = float(np.mean(v)) if v else np.nan
    return out, kept, total, bucket


def load_all(folder, ids, ideas, subs, E, which_list, k_list, a_spans, a_emb, i_emb):
    res = {}
    for n, i in enumerate(ids):
        res[i] = process_idea(Path(folder) / f"{i:04d}.jsonl.gz", i, ideas, subs, E, a_spans, a_emb, i_emb, which_list, k_list)
        if (n + 1) % 100 == 0:
            print(f"  processed {n + 1}/{len(ids)}", flush=True)
    return res


def arrays(res, ids, which, tier, k):
    return np.array([res[i][0][(which, tier, k)] for i in ids])  # (n_ideas, 3): real, topic, random_short gains


def twobytwo(score, y, hs, label):
    ok = ~np.isnan(score)
    idx0 = np.where(ok)[0]

    def cell_means(idx):
        return {(n, h): score[idx][(y[idx] == n) & (hs[idx] == h)].mean() for n in (0, 1) for h in (0, 1)}

    m0 = cell_means(idx0)
    contrast = lambda m: (m[(1, 1)] - m[(1, 0)]) - (m[(0, 1)] - m[(0, 0)])
    rng = np.random.default_rng(0)
    bs = {"int": [], "nov_ls": [], "nov_hs": [], "sim": []}
    for _ in range(1000):
        mb = cell_means(idx0[rng.integers(0, len(idx0), len(idx0))])
        bs["int"].append(contrast(mb))
        bs["nov_ls"].append(mb[(1, 0)] - mb[(0, 0)])
        bs["nov_hs"].append(mb[(1, 1)] - mb[(0, 1)])
        bs["sim"].append(0.5 * ((mb[(0, 1)] - mb[(0, 0)]) + (mb[(1, 1)] - mb[(1, 0)])))
    N_INTERVALS["n"] += 4
    ci = lambda v: np.percentile(v, [2.5, 97.5])
    X = np.c_[np.ones(len(idx0)), y[idx0], hs[idx0], y[idx0] * hs[idx0]].astype(float)
    beta, *_ = np.linalg.lstsq(X, score[idx0], rcond=None)
    resid = score[idx0] - X @ beta
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (resid @ resid) / (len(idx0) - 4))
    p = 2 * stats.t.sf(np.abs(beta / se), len(idx0) - 4)
    nov_ls, nov_hs = m0[(1, 0)] - m0[(0, 0)], m0[(1, 1)] - m0[(0, 1)]
    sim = 0.5 * ((m0[(0, 1)] - m0[(0, 0)]) + (m0[(1, 1)] - m0[(1, 0)]))
    n_cell = [int((ok & (y == n) & (hs == h)).sum()) for n in (0, 1) for h in (0, 1)]
    say(f"  {label}: cell n (LN-LS/LN-HS/HN-LS/HN-HS) {n_cell}; means {m0[(0, 0)]:+.4f}/{m0[(0, 1)]:+.4f}/{m0[(1, 0)]:+.4f}/{m0[(1, 1)]:+.4f}")
    say(f"    interaction {contrast(m0):+.4f} [{ci(bs['int'])[0]:+.4f}, {ci(bs['int'])[1]:+.4f}]; novelty effect in low-sim half "
        f"{nov_ls:+.4f} [{ci(bs['nov_ls'])[0]:+.4f}, {ci(bs['nov_ls'])[1]:+.4f}], high-sim half {nov_hs:+.4f} "
        f"[{ci(bs['nov_hs'])[0]:+.4f}, {ci(bs['nov_hs'])[1]:+.4f}]; similarity effect {sim:+.4f} [{ci(bs['sim'])[0]:+.4f}, {ci(bs['sim'])[1]:+.4f}]")
    say("    OLS beta (se, p): " + "; ".join(f"{nm} {b:+.4f} ({s_:.4f}, p={pp:.2f})"
                                            for nm, b, s_, pp in zip(["const", "nov", "sim", "nov:sim"], beta, se, p)))


def parse_first_ci(path, startswith, nth=0):
    for l in Path(path).read_text(encoding="utf-8").splitlines():
        if l.strip().startswith(startswith):
            m = re.findall(r"(\d\.\d{3}) \[(\d\.\d{3}), (\d\.\d{3})\]", l)
            if m:
                return "{} [{}, {}]".format(*m[nth])
    return "n/a"


def report_set(name, ids, res, ideas, E, k_list, y_all, ids_all, len_all):
    """All tables for one analysed set of ideas (a subset of ids_all)."""
    pos = {i: n for n, i in enumerate(ids_all)}
    sel = np.array([pos[i] for i in ids])
    y = y_all[sel]
    ln = len_all[sel]
    say(f"\n################ {name}: {len(ids)} ideas (low {int((~y).sum())}, high {int(y.sum())}) ################")
    say("Primary score = real - topic_only (V_topic_k - V_real_k), nats/token; AUROC low vs high, high positive, sign as is.")
    for which in ("minilm", "tfidf"):
        say(f"\n-- AUROC [95% CI] by tier x k, E = {'MiniLM top-20 (primary)' if which == 'minilm' else 'TF-IDF top-20 (robustness)'} --")
        say(f"{'tier':9}" + "".join(f"{'k=' + str(k):>24}" for k in k_list))
        for tier in TIERS:
            cells = []
            for k in k_list:
                A = arrays(res, ids, which, tier, k)
                cells.append(fmt(auc(y, A[:, 0] - A[:, 1])))
            mark = "  <-- primary at k=4" if tier == "T2@0.70" else ""
            say(f"{tier:9}" + "".join(f"{c:>24}" for c in cells) + mark)
    say("\n-- k = 4: mean primary gain [95% CI], mean real / topic_only gain, share of E-abstract tokens kept (MiniLM E | TF-IDF E) --")
    for tier in TIERS:
        row = [tier.ljust(9)]
        for which in ("minilm", "tfidf"):
            A = arrays(res, ids, which, tier, 4)
            tot = sum(res[i][2][which] for i in ids)
            kept = sum(res[i][1][(which, tier)] for i in ids) / tot
            row.append(f"{fm(mean_ci(A[:, 0] - A[:, 1]))}  real {np.nanmean(A[:, 0]):+.4f} topic {np.nanmean(A[:, 1]):+.4f}  kept {kept:6.1%}")
        say("  |  ".join(row))
    say("\n-- gain by token position, k = 4, MiniLM E: mean primary gain [CI] / AUROC [CI] --")
    for tier in ("T-old", "T0", "T1", "T2@0.70"):
        for bname, _, _ in BUCKETS:
            v = np.array([res[i][3][("minilm", tier, bname)] for i in ids])
            if np.isnan(v).all():
                continue
            say(f"  {tier:8} positions {bname:8} {fm(mean_ci(v))}   AUROC {fmt(auc(y, v))}   (ideas with tokens: {int((~np.isnan(v)).sum())})")
    say("\n-- random_short (matched-length unrelated text), MiniLM E: mean gain V_before - V_after [CI]; AUROC of (real - random_short) --")
    for tier in ("T0", "T2@0.70"):
        for k in k_list:
            A = arrays(res, ids, "minilm", tier, k)
            say(f"  {tier:8} k={k}: random_short gain {fm(mean_ci(A[:, 2]))}; real - random_short AUROC {fmt(auc(y, A[:, 0] - A[:, 2]))}"
                f"; random_short alone AUROC {fmt(auc(y, A[:, 2]))}")
    A = arrays(res, ids, "minilm", "T2@0.70", 4)
    prim = A[:, 0] - A[:, 1]
    ok = ~np.isnan(prim)
    rho, p = stats.spearmanr(prim[ok], ln[ok])
    b = np.polyfit(ln[ok], prim[ok], 1)
    resid = np.full(len(prim), np.nan)
    resid[ok] = prim[ok] - np.polyval(b, ln[ok])
    say(f"\n-- length: Spearman(primary T2@0.70 k=4 MiniLM, idea tokens) {rho:+.3f} (p={p:.3g}); AUROC with length partialled "
        f"(linear residual) {fmt(auc(y, resid))}; idea length alone {fmt(auc(y, ln.astype(float)))} --")
    sim = np.array([np.mean(E[str(i)]["sim_minilm"]) for i in ids])
    hs = sim > np.median(sim)
    say("\n-- 2x2 novelty (reviewer score, a stand-in for interestingness) x similarity (median split of mean top-20 MiniLM cosine); "
        "descriptive --")
    for tier in ("T0", "T2@0.70"):
        A = arrays(res, ids, "minilm", tier, 4)
        twobytwo(A[:, 0] - A[:, 1], y.astype(int), hs.astype(int), f"outcome = primary at {tier}, k=4, MiniLM E")
    return y, ln


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "results" / "partB"))
    ap.add_argument("--full-dir", default=str(ROOT / "results" / "partB_full"))
    ap.add_argument("--selftest", default=None, help="folder; label-free checks only, partial results allowed")
    ap.add_argument("--dryrun", action="store_true", help="code test on a partial run with random labels; writes nothing")
    a = ap.parse_args()
    ideas = json.loads(TRAIN.read_text(encoding="utf-8"))  # train split only
    subs = json.loads((ROOT / "data" / "iclr2024_submissions.json").read_text(encoding="utf-8"))
    E = json.loads(E_FILE.read_text(encoding="utf-8"))

    if a.selftest:
        folder = Path(a.selftest)
        ids = sorted(int(p.name[:4]) for p in folder.glob("*.jsonl.gz"))
        need = {x for i in ids for x in E[str(i)]["E_minilm"] + E[str(i)]["E_tfidf"]}
        a_spans, a_emb, i_emb = sentence_embeddings(ideas, subs, sorted(need), ids)
        res = load_all(folder, ids, ideas, subs, E, ["minilm", "tfidf"], [1, 2, 4, 8], a_spans, a_emb, i_emb)
        print(f"selftest on {len(ids)} ideas {ids} (no labels used)")
        for which in ("minilm", "tfidf"):
            tot = sum(res[i][2][which] for i in ids)
            print(f"  E={which}: tokens {tot}; kept share " + ", ".join(
                f"{t} {sum(res[i][1][(which, t)] for i in ids) / tot:.1%}" for t in TIERS))
        print("  finite gains (T0, k=4):", all(np.isfinite(res[i][0][("minilm", "T0", 4)]).all() for i in ids))
        return

    man = json.loads((Path(a.dir) / "manifest.json").read_text(encoding="utf-8"))
    ids = man["idea_ids"]
    missing = [i for i in ids if not (Path(a.dir) / f"{i:04d}.jsonl.gz").exists()]
    if a.dryrun:  # code test on a partial run: RANDOM labels (coin flips), nothing real is looked at, nothing is written
        rs = np.random.default_rng(123)
        ids = [i for i in ids if i not in set(missing)]
        labels = {i: int(rs.choice([1, 5])) for i in ids}
        print(f"DRY RUN with random labels on {len(ids)} ideas", flush=True)
    else:
        if missing:
            sys.exit(f"REFUSING: {len(missing)} of {len(ids)} ideas are not done yet (no peeking before the run is complete)")
        labels = {i: ideas[i]["novelty_score"] for i in ids}
    y_all = np.array([labels[i] >= 4 for i in ids])
    len_all = np.array([len(__import__("score_ideas").AutoTokenizer.from_pretrained(
        __import__("score_ideas").MODELS["160m"], local_files_only=True)(idea_text(ideas[i]), add_special_tokens=False)["input_ids"])
        for i in ids])
    need = {x for i in ids for x in E[str(i)]["E_minilm"] + E[str(i)]["E_tfidf"]}
    print(f"embedding sentences for {len(need)} abstracts and {len(ids)} ideas (cached) ...", flush=True)
    a_spans, a_emb, i_emb = sentence_embeddings(ideas, subs, sorted(need), ids)
    print("processing Part B files ...", flush=True)
    res = load_all(a.dir, ids, ideas, subs, E, ["minilm", "tfidf"], man["k_list"], a_spans, a_emb, i_emb)
    sub300 = {json.loads(l)["idx"] for l in (ROOT / "results" / "scored_ideas.jsonl").read_text(encoding="utf-8").splitlines()}
    say(f"Experiment 3 Part B analysis. Manifest: lr {man['lr']}, k {man['k_list']}, budget {man['abstract_budget']}, "
        f"git {man['git_commit'][:8]}, {len(ids)} ideas. Decision rule is applied to the full set at T2@0.70, k=4, MiniLM E.")
    y755, ln755 = report_set("FULL SET (all low/high train ideas)", ids, res, ideas, E, man["k_list"], y_all, ids, len_all)
    ids300 = [i for i in ids if i in sub300]
    report_set("300-IDEA SUBSET of Experiments 1/2", ids300, res, ideas, E, man["k_list"], y_all, ids, len_all)

    # ---- full-length sensitivity
    fman = Path(a.full_dir) / "manifest.json"
    full_note = "full-length run not found"
    if fman.exists():
        fm_ = json.loads(fman.read_text(encoding="utf-8"))
        miss = [i for i in fm_["idea_ids"] if not (Path(a.full_dir) / f"{i:04d}.jsonl.gz").exists()]
        if miss:
            full_note = f"full-length run incomplete ({len(miss)} ideas missing)"
        else:
            fres = load_all(a.full_dir, ids, ideas, subs, E, ["minilm"], [4], a_spans, a_emb, i_emb)
            say("\n################ FULL-LENGTH ABSTRACT SENSITIVITY (no 256-token cut, MiniLM E, k=4), full set ################")
            for tier in TIERS:
                A = arrays(fres, ids, "minilm", tier, 4)
                B = arrays(res, ids, "minilm", tier, 4)
                tot = sum(fres[i][2]["minilm"] for i in ids)
                kept = sum(fres[i][1][("minilm", tier)] for i in ids) / tot
                say(f"  {tier:8} full AUROC {fmt(auc(y755, A[:, 0] - A[:, 1]))}  mean gain {fm(mean_ci(A[:, 0] - A[:, 1]))}  kept {kept:6.1%}"
                    f"   | 256-token primary {fmt(auc(y755, B[:, 0] - B[:, 1]))}")
            for name, lo, hi in BUCKETS:
                v = np.array([fres[i][3][("minilm", "T2@0.70", name)] for i in ids])
                if not np.isnan(v).all():
                    say(f"  T2@0.70 positions {name:8} mean primary gain {fm(mean_ci(v))}   AUROC {fmt(auc(y755, v))}")
            full_note = "done"

    # ---- comparison table
    A4 = arrays(res, ids, "minilm", "T2@0.70", 4)
    pri = A4[:, 0] - A4[:, 1]
    ids300_pos = [n for n, i in enumerate(ids) if i in sub300]
    say("\n################ COMPARISON (AUROC low vs high [95% CI]) ################")
    say("Part B and Part A on the full set (n=%d); in-context rows on the 300-idea subset, with Part B on the same 300 for comparison." % len(ids))
    ro = ROOT / "results" / "exp3_readonly_stats.txt"
    pa = ROOT / "results" / "exp3_partA.txt"
    for tier in ("T0", "T1", "T2@0.70"):
        Af = arrays(res, ids, "minilm", tier, 4)
        say(f"  Part B (160m, learning, k=4, MiniLM E) {tier:8} full {fmt(auc(y_all, Af[:, 0] - Af[:, 1]))}   300-subset "
            f"{fmt(auc(y_all[ids300_pos], (Af[:, 0] - Af[:, 1])[ids300_pos]))}")
    for model in ("160m", "1.4b"):
        for tier in ("T0", "T1"):
            say(f"  in-context {model}, MiniLM E, non-copied {tier}: {parse_first_ci(ro, f'{model}  minilm  {tier}')}  (300 ideas)")
    say(f"  Part A (full set): A1 perplexity {parse_first_ci(pa, 'A1 idea perplexity ')}; A2 semantic distance "
        f"{parse_first_ci(pa, 'A2 semantic distance ')}; A3 idea length {parse_first_ci(pa, 'A3 idea length')}")

    # ---- decision
    prim_auc = auroc_ci(y_all, pri) if not np.isnan(pri).any() else auc(y_all, pri)
    gain = mean_ci(pri)
    includes_half = prim_auc[1] <= 0.5 <= prim_auc[2]
    below_bar = prim_auc[0] < 0.63
    gain_incl0 = gain[1] <= 0 <= gain[2]
    if includes_half and below_bar and gain_incl0:
        verdict = "FAIL"
    elif prim_auc[1] > 0.5:
        verdict = "CONTINUE"
    else:
        verdict = "INCONCLUSIVE"
    say(f"\nDECISION (frozen rule, T2@0.70, k=4, MiniLM E, full set): AUROC {fmt(prim_auc)} (CI includes 0.5: {includes_half}; point < 0.63: "
        f"{below_bar}); mean (real - topic_only) gain {fm(gain)} (CI includes 0: {gain_incl0}) -> {verdict}")
    say(f"Intervals examined in this analysis (AUROC and bootstrap CIs, no multiplicity correction): {N_INTERVALS['n']}. "
        f"Full-length run: {full_note}.")
    if a.dryrun:
        print("dry run finished (random labels; not written)")
        return
    (ROOT / "results" / "exp3_partB.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote results/exp3_partB.txt")


if __name__ == "__main__":
    main()

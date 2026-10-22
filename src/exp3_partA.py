"""Experiment 3, Part A: baseline measures of the idea alone (no E, no fine-tuning). See plan.md, "Experiment 3".

A1 idea perplexity: exp(mean NLL of the idea tokens) given BOS, pythia-160m r50f5173d, fp32, CPU.
A2 semantic distance: 1 - mean MiniLM cosine between the idea and its own related-work abstracts (embeddings cached in
   data/emb_train_related_works.npy). Implementation choice not fixed by the spec: related works dated after the idea's
   venue year are dropped (as in leakage_test.py and pilot_scorer.py); the unfiltered version is reported as a sensitivity.
A3 idea length in pythia tokens.
A4 inverted-U check for A1 and A2: P(high) by tercile, and 5-fold CV logistic regression on [x] vs [x, x^2].
All on the low (1-2) vs high (4-5) ideas among the 1,104 train ideas and among the 100-idea subset (rank < 25 in
results/scored_ideas.jsonl). AUROC has high as the positive class and the sign is reported as is. Train split only.
Usage: python exp3_partA.py     (writes results/exp3_partA.txt and results/exp3_partA_scores.csv)
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_scores import auroc_ci, fmt  # noqa: E402
from score_ideas import MODELS, ROOT, TRAIN, idea_text  # noqa: E402

MINILM = (r"D:\interestingness\hf_cache\models--sentence-transformers--all-MiniLM-L6-v2\snapshots"
          r"\1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
EMB_RW = ROOT / "data" / "emb_train_related_works.npy"
EMB_RW_KEYS = ROOT / "data" / "emb_train_related_works.keys.json"
OUT = ROOT / "results" / "exp3_partA.txt"
CSV = ROOT / "results" / "exp3_partA_scores.csv"
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


ideas = json.loads(TRAIN.read_text(encoding="utf-8"))  # train split only
n = len(ideas)
label = np.array([r["novelty_score"] for r in ideas])
year = np.array([int(r["venueid"].split("/")[1]) for r in ideas])
sub100 = np.zeros(n, bool)
for l in (ROOT / "results" / "scored_ideas.jsonl").read_text(encoding="utf-8").splitlines():
    rec = json.loads(l)
    if rec["rank"] < 25:
        sub100[rec["idx"]] = True
assert sub100.sum() == 100

# ---------------------------------------------------------------- A3 and A1 (pythia-160m)
tok = AutoTokenizer.from_pretrained(MODELS["160m"], local_files_only=True)
ids = [tok(idea_text(r), add_special_tokens=False)["input_ids"] for r in ideas]
a3 = np.array([len(x) for x in ids], float)
model = AutoModelForCausalLM.from_pretrained(MODELS["160m"], local_files_only=True, dtype=torch.float32).eval()
nll = np.zeros(n)
with torch.inference_mode():
    for i, x in enumerate(ids):
        t = torch.tensor([[tok.eos_token_id] + x])
        lg = model(t).logits[0, :-1].float()
        nll[i] = torch.nn.functional.cross_entropy(lg, t[0, 1:]).item()
a1 = np.exp(nll)
print("A1 done", flush=True)

# ---------------------------------------------------------------- A2 (MiniLM)
E_idea = np.load(ROOT / "data" / "emb_train_ideas.npy")
assert E_idea.shape[0] == n
rw_texts = sorted({w["abstract"] for r in ideas for w in r["related_works"] if w.get("abstract")})
keys = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in rw_texts]
if EMB_RW.exists() and json.loads(EMB_RW_KEYS.read_text()) == keys:
    E_rw = np.load(EMB_RW)
else:
    st = SentenceTransformer(MINILM, device="cpu")
    st.max_seq_length = 512  # same settings as similarity_report.py
    E_rw = st.encode(rw_texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    np.save(EMB_RW, E_rw)
    EMB_RW_KEYS.write_text(json.dumps(keys))
row = {t: i for i, t in enumerate(rw_texts)}
a2, a2_all, n_rw, n_rw_all = np.zeros(n), np.zeros(n), np.zeros(n, int), np.zeros(n, int)
for i, r in enumerate(ideas):
    ws = [w for w in r["related_works"] if w.get("abstract")]
    keep = [w for w in ws if w["year"] <= year[i]]
    a2[i] = 1 - float((E_rw[[row[w["abstract"]] for w in keep]] @ E_idea[i]).mean())
    a2_all[i] = 1 - float((E_rw[[row[w["abstract"]] for w in ws]] @ E_idea[i]).mean())
    n_rw[i], n_rw_all[i] = len(keep), len(ws)
assert n_rw.min() > 0
with open(CSV, "w", encoding="utf-8") as f:
    f.write("idx,label,venue_year,in_subset100,tokens,nll_mean,perplexity,sem_dist,sem_dist_nofilter,n_rel_kept,n_rel_all\n")
    for i in range(n):
        f.write(f"{i},{label[i]},{year[i]},{int(sub100[i])},{int(a3[i])},{nll[i]:.6f},{a1[i]:.4f},{a2[i]:.6f},"
                f"{a2_all[i]:.6f},{n_rw[i]},{n_rw_all[i]}\n")

# ---------------------------------------------------------------- analysis
measures = {"A1 idea perplexity": a1, "A2 semantic distance": a2, "A3 idea length (tokens)": a3}


def residualise(x, z):
    b = np.polyfit(z, x, 1)
    return x - np.polyval(b, z)


def cv_auroc(X, y, seed=0):
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return oof


def paired_diff_ci(y, p1, p2, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    while len(d) < n_boot:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            d.append(roc_auc_score(y[i], p2[i]) - roc_auc_score(y[i], p1[i]))
    return roc_auc_score(y, p2) - roc_auc_score(y, p1), *np.percentile(d, [2.5, 97.5])


summary = []
for set_name, mask in (("all 1,104 train ideas", np.ones(n, bool)), ("the 100-idea subset", sub100)):
    m = mask & ((label <= 2) | (label >= 4))
    y = label[m] >= 4
    ln = a3[m]
    say(f"\n===== {set_name}: {int(mask.sum())} ideas, low/high only n={int(m.sum())} (low {int((~y).sum())}, high {int(y.sum())}) =====")
    say("AUROC low vs high (high = positive class; > 0.5 means a larger value goes with high novelty; sign as is)")
    rows = {}
    for name, x in measures.items():
        rows[name] = auroc_ci(y, x[m])
        rho, p = spearmanr(x[m], ln)
        extra = "" if name.startswith("A3") else f"   Spearman with length {rho:+.3f} (p={p:.3g})"
        say(f"  {name:26} {fmt(rows[name])}{extra}")
        if not name.startswith("A3"):
            rows[name + " | length partialled"] = auroc_ci(y, residualise(x[m], ln))
            say(f"  {name + ' | length partialled':26} {fmt(rows[name + ' | length partialled'])}   (linear residual on token length)")
    rows["A2 no year filter"] = auroc_ci(y, a2_all[m])
    say(f"  {'A2, no year filter':26} {fmt(rows['A2 no year filter'])}   (sensitivity: all {int(n_rw_all[m].sum())} related works; "
        f"year filter drops {int(n_rw_all[m].sum() - n_rw[m].sum())})")
    say("A4 inverted-U check")
    for name, x in (("A1 idea perplexity", a1), ("A2 semantic distance", a2)):
        xv = x[m]
        edges = np.percentile(xv, [100 / 3, 200 / 3])
        terc = np.digitize(xv, edges)
        ph = [(int(y[terc == k].sum()), int((terc == k).sum())) for k in range(3)]
        say(f"  {name}: P(high) by tercile (low x -> high x): " + ", ".join(f"{h / c:.3f} ({h}/{c})" for h, c in ph))
        z = (xv - xv.mean()) / xv.std()
        o1, o2 = cv_auroc(z[:, None], y), cv_auroc(np.c_[z, z ** 2], y)
        c1, c2 = auroc_ci(y, o1), auroc_ci(y, o2)
        d = paired_diff_ci(y, o1, o2)
        say(f"    5-fold CV logistic AUROC  [x] {fmt(c1)}   [x, x^2] {fmt(c2)}   difference {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]")
        rows[name + " CV [x]"], rows[name + " CV [x,x^2]"] = c1, c2
    summary.append((set_name, int(m.sum()), rows))

say("\n===== one-table summary: AUROC low vs high [95% CI] =====")
cols = [f"{s} (n={k})" for s, k, _ in summary]
say(f"{'measure':34}" + "".join(f"{c:>36}" for c in cols))
for name in ["A1 idea perplexity", "A2 semantic distance", "A3 idea length (tokens)", "A1 idea perplexity | length partialled",
             "A2 semantic distance | length partialled", "A1 idea perplexity CV [x]", "A1 idea perplexity CV [x,x^2]",
             "A2 semantic distance CV [x]", "A2 semantic distance CV [x,x^2]"]:
    say(f"{name:34}" + "".join(f"{fmt(r[name]):>36}" for _, _, r in summary))
say("Reference points: mean top-20 MiniLM similarity to E 0.486 [0.419, 0.554] (300 ideas) / 0.511 [0.396, 0.621] (100 ideas); "
    "idea length in the 100-idea report 0.667 [0.554, 0.768]; bar 0.63.")
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote {OUT}")

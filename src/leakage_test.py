"""Step 1: can trivial, idea-independent features predict the novelty label?

Train split only. Features come from venue year, related-work metadata and idea length.
No model input here ever contains novelty_reasoning or novelty_score (score is only the target).
"""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TRAIN = Path(r"D:\RINoBench\data\final_benchmark_dataset\train.json")  # test.json is never opened
OUT = Path(__file__).resolve().parent.parent / "results"
SEED = 0
FIELDS = ("problem_statement", "objective", "solution_approach")
FEATURES = ["venue_year", "n_related_works", "idea_words", "problem_words", "objective_words",
            "approach_words", "mean_rw_year", "max_rw_year", "frac_dropped"]


def load():
    data = json.loads(TRAIN.read_text(encoding="utf-8"))
    counts = dict(sorted(Counter(r["novelty_score"] for r in data).items()))
    print(f"train records: {len(data)} (expected 1104); class counts: {counts} "
          f"(expected {{1: 60, 2: 239, 3: 349, 4: 322, 5: 134}})")
    return data


def featurize(data):
    rows, dropped_total, rw_total, empty = [], 0, 0, 0
    for r in data:
        vy = int(r["venueid"].split("/")[1])
        years = [w["year"] for w in r["related_works"]]
        kept = [y for y in years if y <= vy]  # year > venue year = likely wrong match
        dropped_total += len(years) - len(kept)
        rw_total += len(years)
        empty += not kept
        idea = r["research_idea"]
        words = {f: len(idea[f].split()) for f in FIELDS}
        rows.append([
            vy, len(kept), sum(words.values()), words["problem_statement"], words["objective"],
            words["solution_approach"], np.mean(kept) if kept else np.nan,
            max(kept) if kept else np.nan, (len(years) - len(kept)) / len(years),
        ])
    X = np.array(rows, dtype=float)
    print(f"related works dropped by year filter: {dropped_total} of {rw_total} ({dropped_total / rw_total:.2%}); "
          f"ideas left with zero related works: {empty}")
    med = np.nanmedian(X, axis=0)  # only matters if some idea lost all its related works
    X = np.where(np.isnan(X), med, X)
    y = np.array([r["novelty_score"] for r in data])
    venue = X[:, 0].astype(int)
    return X, y, venue, dropped_total, rw_total


def auroc_high_vs_low(x, y):
    keep = y != 3
    return roc_auc_score(y[keep] >= 4, x[keep])


def cv_auroc(X, y):
    keep = y != 3
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    s = cross_val_score(model, X[keep], y[keep] >= 4, cv=cv, scoring="roc_auc")
    return s.mean(), s.std()


def bootstrap_ci(X, y, n_boot=1000):
    """95% CI of the pooled out-of-fold AUROC, resampling records with replacement.

    Out-of-fold scores are computed once; only the (label, score) pairs are resampled, so the
    interval covers test-sample noise but not refit variance of the logistic regression.
    """
    keep = y != 3
    Xk, yk = X[keep], y[keep] >= 4
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(model, Xk, yk, cv=cv, method="predict_proba")[:, 1]
    rng = np.random.default_rng(SEED)
    aucs = []
    while len(aucs) < n_boot:
        i = rng.integers(0, len(yk), len(yk))
        if yk[i].min() != yk[i].max():  # need both classes in the resample
            aucs.append(roc_auc_score(yk[i], oof[i]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return roc_auc_score(yk, oof), lo, hi


def main():
    data = load()
    X, y, venue, dropped, total = featurize(data)
    OUT.mkdir(exist_ok=True)
    table, ci_rows = [], []
    for label, mask in [("all", np.ones(len(y), bool)), ("2022", venue == 2022), ("2023", venue == 2023)]:
        n_lowhigh = int((y[mask] != 3).sum())
        for j, name in enumerate(FEATURES):
            x = X[mask, j]
            if np.ptp(x) == 0:  # constant inside a single venue (e.g. venue_year)
                continue
            rho, p = spearmanr(x, y[mask])
            tau = kendalltau(x, y[mask]).statistic  # scipy default is tau-b
            table.append([label, name, int(mask.sum()), n_lowhigh, rho, p, tau, auroc_high_vs_low(x, y[mask])])
        cols = [j for j, n in enumerate(FEATURES) if np.ptp(X[mask, j]) > 0]
        m, s = cv_auroc(X[mask][:, cols], y[mask])
        table.append([label, "ALL_FEATURES (5-fold CV LR)", int(mask.sum()), n_lowhigh, np.nan, np.nan, np.nan, m])
        pooled, lo, hi = bootstrap_ci(X[mask][:, cols], y[mask])
        ci_rows.append([label, int(mask.sum()), n_lowhigh, m, s, pooled, lo, hi])
        print(f"[{label}] combined CV AUROC {m:.3f} +/- {s:.3f} (fold mean/sd) over {len(cols)} features; "
              f"pooled OOF {pooled:.3f}, bootstrap 95% CI [{lo:.3f}, {hi:.3f}]")

    with open(OUT / "leakage_train.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subset", "feature", "n", "n_low_high", "spearman", "spearman_p", "kendall_tau_b", "auroc_high_vs_low"])
        w.writerows(table)

    with open(OUT / "leakage_train_ci.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subset", "n", "n_low_high", "cv_auroc_fold_mean", "cv_auroc_fold_sd",
                    "pooled_oof_auroc", "boot_ci_lo", "boot_ci_hi"])
        w.writerows(ci_rows)

    print(f"\n{'subset':6} {'feature':30} {'n':>5} {'rho':>7} {'p':>8} {'tau_b':>7} {'AUROC':>6}")
    for sub, name, n, nlh, rho, p, tau, auc in table:
        r = "" if np.isnan(rho) else f"{rho:7.3f} {p:8.3f} {tau:7.3f}"
        print(f"{sub:6} {name:30} {n:5d} {r:>24} {auc:6.3f}")
    print(f"\nwrote {OUT / 'leakage_train.csv'}")


if __name__ == "__main__":
    main()

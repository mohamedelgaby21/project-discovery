"""Masar - Experiment 1: padel rally outcome classification.

Retrospective classification of a finished rally (winner / forced error /
unforced error) from structured features taken from my annotation
sheet. Evaluation is leave-one-match-out (2 folds: train on one match, test on
the other). Never a random split.

Usage:  python exp1_rally_outcome.py <annotation.xlsx> <output_dir>
"""
import json
import sys
import warnings

import numpy as np
import openpyxl
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, log_loss, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

CLASSES = ["winner", "forced_error", "unforced_error"]
CMAP = {c: i for i, c in enumerate(CLASSES)}
SEED = 0
N_BOOT = 2000
N_DUMMY_SEEDS = 500

try:  # XGBoost if available, else scikit-learn gradient boosting (same family)
    from xgboost import XGBClassifier
    BOOST_NAME = "XGBoost"
except Exception:
    XGBClassifier = None
    BOOST_NAME = "GradientBoosting (scikit-learn, stand-in for XGBoost)"


def secs(t):
    m, s = str(t).split(":")
    return int(m) * 60 + float(s)


def load(path):
    ws = openpyxl.load_workbook(path, data_only=True)["Annotate"]
    hd = {c.value: c.column for c in ws[1]}
    rows = [{k: ws.cell(r, c).value for k, c in hd.items()}
            for r in range(2, ws.max_row + 1) if ws.cell(r, 1).value]
    df = pd.DataFrame(rows)
    df = df[(df["complete"] == "yes") & (df["outcome"].isin(CLASSES))].copy()
    return df.reset_index(drop=True)


def features(df):
    # point_end_reason is NOT used: it nearly spells out the label (leakage).
    X = pd.DataFrame({
        "final_class": df["shot1_class"],
        "final_subtype": df["shot1_subtype"].fillna("none"),
        "final_after_wall": df["shot1_after_wall"].fillna(0).astype(int),
        "prev1_class": df["shot2_class"],
        "prev2_class": df["shot3_class"],
        "hitter_side": df["final_hitter_team"],
        "n_shots": df["n_labelled_shots"].astype(float),
        "duration": df["end_time"].map(secs) - df["start_time"].map(secs),
    })
    return X


CONTEXT_COLS = ["prev1_class", "prev2_class", "hitter_side"]


def encode(X):
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    return pd.get_dummies(X, columns=cat).astype(float)


def make_models():
    m = {
        "Dummy (most frequent)": DummyClassifier(strategy="prior"),
        "Logistic regression": LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced"),
        "Random forest": RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                                random_state=SEED),
    }
    if XGBClassifier is not None:
        m[BOOST_NAME] = XGBClassifier(n_estimators=100, max_depth=2, learning_rate=0.1,
                                      random_state=SEED, eval_metric="mlogloss")
    else:
        m[BOOST_NAME] = GradientBoostingClassifier(n_estimators=100, max_depth=2,
                                                   learning_rate=0.1, random_state=SEED)
    return m


def fit_predict(name, model, Xtr, ytr, Xte):
    if name.startswith("Gradient") or name == "XGBoost":
        model.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
    else:
        model.fit(Xtr, ytr)
    p = np.zeros((len(Xte), 3))
    p[:, model.classes_.astype(int)] = model.predict_proba(Xte)
    return p


def boot_ci(y, pred, rng):
    vals = []
    n = len(y)
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        vals.append(f1_score(y[i], pred[i], labels=[0, 1, 2], average="macro", zero_division=0))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def run(X, y, match, with_ci=True):
    out = {}
    rng = np.random.default_rng(SEED)
    for test_m in ["F", "M"]:
        tr, te = (match != test_m).values, (match == test_m).values
        Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
        fold = {"n_train": int(tr.sum()), "n_test": int(te.sum()),
                "test_counts": {CLASSES[i]: int((yte == i).sum()) for i in range(3)}}
        for name, model in make_models().items():
            p = fit_predict(name, model, Xtr, ytr, Xte)
            pred = p.argmax(1)
            f1 = f1_score(yte, pred, labels=[0, 1, 2], average="macro", zero_division=0)
            pr, rc, _, _ = precision_recall_fscore_support(yte, pred, labels=[0, 1, 2], zero_division=0)
            res = {"macro_f1": float(f1),
                   "log_loss": float(log_loss(yte, np.clip(p, 1e-15, 1), labels=[0, 1, 2])),
                   "precision": dict(zip(CLASSES, map(float, pr))),
                   "recall": dict(zip(CLASSES, map(float, rc))),
                   "confusion": confusion_matrix(yte, pred, labels=[0, 1, 2]).tolist()}
            if with_ci:
                res["macro_f1_ci95"] = boot_ci(yte, pred, rng)
            fold[name] = res
        # stratified random dummy: random guesses drawn from training class frequencies
        prior = np.bincount(ytr, minlength=3) / len(ytr)
        f1s = [f1_score(yte, np.random.default_rng(s).choice(3, size=len(yte), p=prior),
                        labels=[0, 1, 2], average="macro", zero_division=0)
               for s in range(N_DUMMY_SEEDS)]
        fold["Dummy (stratified random)"] = {
            "macro_f1": float(np.mean(f1s)),
            "log_loss": float(log_loss(yte, np.tile(prior, (len(yte), 1)), labels=[0, 1, 2]))}
        out[test_m] = fold
    return out


def main(path, outdir):
    df = load(path)
    X = encode(features(df))
    y = df["outcome"].map(CMAP).values
    match = df["match"]
    full = run(X, y, match)

    Xnc = encode(features(df).drop(columns=CONTEXT_COLS))
    noctx = run(Xnc, y, match, with_ci=False)

    result = {"n_rallies": int(len(df)),
              "class_counts": {c: int((y == i).sum()) for i, c in enumerate(CLASSES)},
              "per_match_counts": {m: {c: int(((match == m) & (y == i)).sum()) for i, c in enumerate(CLASSES)}
                                   for m in "FM"},
              "boosting_model_used": BOOST_NAME, "n_features": int(X.shape[1]),
              "full_features": full, "without_context_features": noctx}
    with open(f"{outdir}/exp1_results.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    r = main(sys.argv[1], sys.argv[2])
    print(json.dumps({k: r[k] for k in ["n_rallies", "class_counts", "per_match_counts",
                                        "boosting_model_used", "n_features"]}, indent=1))

"""
Learned baseline + hybrid router.

1. Train a character n-gram TF-IDF + linear SVM meter classifier on the
   APCD2 train split (diacritics stripped, so it does not depend on them).
2. Compare with the rule-based scanner on the same test set.
3. Hybrid: trust the rule-based verifier when it finds an exact template
   match (distance 0), otherwise fall back to the learned model.

Usage: python scripts/train_baseline.py data/APCD_plus_porse_train.csv data/APCD_plus_porse_test.csv [n_train]
"""
import json
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diwan import ENGLISH, MeterClassifier, scan  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DIAC = re.compile("[ً-ْٰـ]")
LETTER = re.compile("[ء-ي]")


def prep(h1: str, h2: str) -> str:
    return DIAC.sub("", f"{h1} # {h2}")


def load(path, n=None, seed=0):
    df = pd.read_csv(path, usecols=["البحر", "الشطر الايمن", "الشطر الايسر"]).fillna("")
    df = df[df["البحر"].isin(ENGLISH)]
    if n and len(df) > n:
        df = df.sample(n, random_state=seed)
    return df["الشطر الايمن"].astype(str).tolist(), df["الشطر الايسر"].astype(str).tolist(), df["البحر"].tolist()


def main(train_csv, test_csv, n_train=500_000):
    n_train = int(n_train)
    tr1, tr2, ytr = load(train_csv, n_train)
    te1, te2, yte = load(test_csv)
    print(f"train {len(ytr)}  test {len(yte)}")

    t0 = time.time()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=400_000,
                          sublinear_tf=True, dtype=np.float32)
    Xtr = vec.fit_transform([prep(a, b) for a, b in zip(tr1, tr2)])
    clf = LinearSVC(C=0.5)
    clf.fit(Xtr, ytr)
    t_train = time.time() - t0
    Xte = vec.transform([prep(a, b) for a, b in zip(te1, te2)])
    ml_pred = clf.predict(Xte)

    # rule-based on the same test set
    priors = pd.Series(ytr).value_counts().to_dict()
    rb = MeterClassifier(priors=priors)
    rb_pred, rb_dist, _ = rb.classify_patterns([scan(x) for x in te1], [scan(x) for x in te2])
    rb_pred = np.array(rb_pred)

    ratio = np.array([len(DIAC.findall(a + b)) / max(1, len(LETTER.findall(a + b))) for a, b in zip(te1, te2)])
    yte = np.array(yte)
    hybrid = np.where(rb_dist == 0, rb_pred, ml_pred)

    def summarize(pred):
        out = {"accuracy": round(accuracy_score(yte, pred), 4),
               "macro_f1": round(f1_score(yte, pred, average="macro"), 4)}
        for name, m in [("diacritized_ratio>=0.5", ratio >= 0.5), ("undiacritized_ratio<0.3", ratio < 0.3)]:
            out[name] = round(accuracy_score(yte[m], pred[m]), 4)
        return out

    report = {
        "n_train": len(ytr), "n_test": int(len(yte)),
        "n_test_diacritized_ratio>=0.5": int((ratio >= 0.5).sum()),
        "train_seconds": round(t_train, 1),
        "rule_based": summarize(rb_pred),
        "char_ngram_svm": summarize(ml_pred),
        "hybrid_verifier_then_svm": summarize(hybrid),
        "hybrid_routed_to_rules_fraction": round(float((rb_dist == 0).mean()), 4),
        "rule_based_accuracy_on_exact_matches": round(float((rb_pred == yte)[rb_dist == 0].mean()), 4),
        "svm_accuracy_on_those_same_verses": round(float((ml_pred == yte)[rb_dist == 0].mean()), 4),
    }
    (ROOT / "results" / "baseline_vs_rules.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"vectorizer": vec, "model": clf}, ROOT / "models" / "char_svm.joblib", compress=3)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])

"""
Learned fusion: combine the rule-based engine's per-meter edit distances
with the char n-gram SVM's scores, using a gradient-boosted classifier.

Features per verse (35):
  - 16 per-meter edit distances, hemistich 1   (rule-based scanner)
  - 16 per-meter edit distances summed over both hemistichs
  -  diacritization ratio, scanned lengths of both hemistichs
  + 16 SVM decision scores  (total 51)

The SVM (from train_baseline.py) is trained on one 200K sample of the train
split; the fusion model is trained on a *disjoint* 100K sample so it learns
how much to trust each source on unseen data. Evaluated on the APCD2 test set.

Usage: python scripts/train_fusion.py data/APCD_plus_porse_train.csv data/APCD_plus_porse_test.csv
"""
import json
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diwan import ENGLISH, MeterClassifier, scan  # noqa: E402
from train_baseline import DIAC, LETTER, prep  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def features(h1, h2, rb, svm):
    p1 = [scan(x) for x in h1]
    p2 = [scan(x) for x in h2]
    d1 = rb.meter_distances(p1)
    d2 = rb.meter_distances(p2)
    miss = np.array([p == "" for p in p2])[:, None]
    tot = d1 + np.where(miss, 0, d2)
    ratio = np.array([len(DIAC.findall(a + b)) / max(1, len(LETTER.findall(a + b))) for a, b in zip(h1, h2)])
    lens = np.array([[len(a), len(b)] for a, b in zip(p1, p2)])
    s = svm["model"].decision_function(svm["vectorizer"].transform([prep(a, b) for a, b in zip(h1, h2)]))
    X = np.hstack([d1, tot, ratio[:, None], lens, s]).astype(np.float32)
    return X, ratio, tot


def main(train_csv, test_csv):
    svm = joblib.load(ROOT / "models" / "char_svm.joblib")
    df = pd.read_csv(train_csv, usecols=["البحر", "الشطر الايمن", "الشطر الايسر"]).fillna("")
    df = df[df["البحر"].isin(ENGLISH)]
    used = df.sample(200_000, random_state=0).index          # the SVM's training rows
    fus = df.drop(used).sample(100_000, random_state=1)     # disjoint rows for fusion
    priors = df.loc[used, "البحر"].value_counts().to_dict()
    rb = MeterClassifier(priors=priors)

    t0 = time.time()
    Xf, _, _ = features(fus["الشطر الايمن"].astype(str).tolist(), fus["الشطر الايسر"].astype(str).tolist(), rb, svm)
    yf = fus["البحر"].to_numpy()
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                        early_stopping=True, random_state=0)
    gb.fit(Xf, yf)
    t_train = time.time() - t0

    te = pd.read_csv(test_csv, usecols=["البحر", "الشطر الايمن", "الشطر الايسر"]).fillna("")
    te = te[te["البحر"].isin(ENGLISH)]
    Xt, ratio, tot = features(te["الشطر الايمن"].astype(str).tolist(), te["الشطر الايسر"].astype(str).tolist(), rb, svm)
    y = te["البحر"].to_numpy()
    pred = gb.predict(Xt)

    def summarize(p):
        return {"accuracy": round(accuracy_score(y, p), 4),
                "macro_f1": round(f1_score(y, p, average="macro"), 4),
                "diacritized_ratio>=0.5": round(accuracy_score(y[ratio >= .5], p[ratio >= .5]), 4),
                "undiacritized_ratio<0.3": round(accuracy_score(y[ratio < .3], p[ratio < .3]), 4)}

    base = json.loads((ROOT / "results" / "baseline_vs_rules.json").read_text())
    report = {
        "n_fusion_train": len(yf), "n_test": int(len(y)), "fusion_train_seconds": round(t_train, 1),
        "rule_based": base["rule_based"],
        "char_ngram_svm": base["char_ngram_svm"],
        "fusion_gbdt": summarize(pred),
        "per_meter_f1_fusion": {ENGLISH[m]: round(f, 4) for m, f in
                                zip(gb.classes_, f1_score(y, pred, average=None, labels=gb.classes_))},
    }
    (ROOT / "results" / "fusion_eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    joblib.dump(gb, ROOT / "models" / "fusion_gbdt.joblib", compress=3)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:3])

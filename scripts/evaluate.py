"""
Evaluate the rule-based scanner + template classifier on the APCD2 test set.

APCD2: Abandah et al. (2020), "Classifying and diacritizing Arabic poems
using deep recurrent neural networks", JKSUCIS. Data:
https://github.com/Gheith-Abandah/classify-arabic-poetry

Usage: python scripts/evaluate.py data/APCD_plus_porse_train.csv data/APCD_plus_porse_test.csv
"""
import collections
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diwan import ENGLISH, MeterClassifier, scan  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
RESULTS.mkdir(exist_ok=True)
DIAC = re.compile("[ً-ْ]")
LETTER = re.compile("[ء-ي]")


def diac_ratio(t: str) -> float:
    return len(DIAC.findall(t)) / max(1, len(LETTER.findall(t)))


def main(train_csv: str, test_csv: str):
    train = pd.read_csv(train_csv, usecols=["البحر"])
    priors = train["البحر"].value_counts().to_dict()

    df = pd.read_csv(test_csv).fillna("")
    df = df[df["البحر"].isin(ENGLISH)]                    # drop prose (نثر)
    h1 = df["الشطر الايمن"].astype(str).tolist()         # right = first hemistich
    h2 = df["الشطر الايسر"].astype(str).tolist()

    t0 = time.time()
    p1 = [scan(x) for x in h1]
    p2 = [scan(x) for x in h2]
    t_scan = time.time() - t0

    clf = MeterClassifier(priors=priors)
    t0 = time.time()
    pred, dist, _ = clf.classify_patterns(p1, p2)
    t_cls = time.time() - t0

    gold = df["البحر"].tolist()
    correct = np.array([a == b for a, b in zip(pred, gold)])
    ratio = np.array([diac_ratio(a + b) for a, b in zip(h1, h2)])
    exact = dist == 0

    per_meter = {}
    for m in ENGLISH:
        mask = np.array([g == m for g in gold])
        if mask.sum():
            per_meter[ENGLISH[m]] = {"n": int(mask.sum()), "accuracy": round(float(correct[mask].mean()), 4)}

    # macro-F1
    labels = [m for m in ENGLISH if m in set(gold)]
    f1s = []
    for m in labels:
        tp = sum(p == m and g == m for p, g in zip(pred, gold))
        fp = sum(p == m and g != m for p, g in zip(pred, gold))
        fn = sum(p != m and g == m for p, g in zip(pred, gold))
        prec = tp / (tp + fp) if tp + fp else 0
        rec = tp / (tp + fn) if tp + fn else 0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0)

    bins = [(0, .3), (.3, .5), (.5, .6), (.6, 1.01)]
    by_diac = {f"{lo:.1f}-{min(hi,1):.1f}": {"n": int(((ratio >= lo) & (ratio < hi)).sum()),
                                           "accuracy": round(float(correct[(ratio >= lo) & (ratio < hi)].mean()), 4)}
               for lo, hi in bins if ((ratio >= lo) & (ratio < hi)).sum()}

    confusion = collections.Counter((ENGLISH[g], ENGLISH[p]) for g, p in zip(gold, pred) if g != p)

    report = {
        "n_verses": len(gold),
        "n_meters": len(labels),
        "accuracy": round(float(correct.mean()), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "exact_template_match_rate": round(float(exact.mean()), 4),
        "accuracy_when_exact_match": round(float(correct[exact].mean()), 4),
        "accuracy_by_diacritization_ratio": by_diac,
        "per_meter": per_meter,
        "top_confusions": [{"gold": g, "pred": p, "count": c} for (g, p), c in confusion.most_common(10)],
        "throughput_verses_per_sec": round(len(gold) / (t_scan + t_cls)),
    }
    (RESULTS / "rule_based_eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    pd.DataFrame({"h1": h1, "h2": h2, "gold": gold, "pred": pred, "p1": p1, "p2": p2, "dist": dist}) \
        .sample(2000, random_state=0).to_csv(RESULTS / "rule_based_sample_predictions.csv", index=False)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:3])

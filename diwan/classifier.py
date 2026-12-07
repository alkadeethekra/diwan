"""
Meter classification and verification by nearest-template matching.

A scanned hemistich (1/0 string) is compared with every valid pattern of
every meter using Levenshtein edit distance. A verse's score for a meter
is the sum of its two hemistichs' distances to that meter's closest
patterns; the predicted meter is the one with the lowest score.

Edit distance (rather than exact match) makes the classifier robust to
scanner errors caused by missing diacritics, poetic licenses, and rare
variants that the templates do not enumerate. Distance 0 means the
hemistich is metrically valid under the templates, which is what the
generation verifier uses.
"""
from __future__ import annotations

import numpy as np
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

from .meters import ALL_PATTERNS
from .scanner import scan

METER_NAMES = list(ALL_PATTERNS)


class MeterClassifier:
    def __init__(self, priors: dict[str, float] | None = None):
        self.patterns: list[str] = []
        self.owner: list[int] = []
        for mi, m in enumerate(METER_NAMES):
            for p in sorted(ALL_PATTERNS[m]):
                self.patterns.append(p)
                self.owner.append(mi)
        self.owner = np.array(self.owner)
        # Tiny tie-breaker: when two meters are equally close (e.g. rajaz vs
        # kāmil with iḍmār everywhere), prefer the more frequent meter.
        pri = np.array([(priors or {}).get(m, 1.0) for m in METER_NAMES], dtype=float)
        pri = pri / pri.sum()
        self.tiebreak = -1e-3 * np.log(pri + 1e-9) / 25.0

    # -- batch scoring ------------------------------------------------------
    def meter_distances(self, patterns: list[str], chunk: int = 20000) -> np.ndarray:
        """(N, n_meters) matrix: min edit distance of each pattern to each meter."""
        out = np.empty((len(patterns), len(METER_NAMES)), dtype=np.int32)
        for s in range(0, len(patterns), chunk):
            d = cdist(patterns[s:s + chunk], self.patterns, scorer=Levenshtein.distance,
                      workers=-1, dtype=np.int32)
            for mi in range(len(METER_NAMES)):
                out[s:s + chunk, mi] = d[:, self.owner == mi].min(axis=1)
        return out

    def classify_patterns(self, p1: list[str], p2: list[str]):
        """Classify verses given scanned hemistich patterns ('' = missing)."""
        d1 = self.meter_distances(p1)
        d2 = self.meter_distances(p2)
        missing2 = np.array([p == "" for p in p2])
        total = d1 + np.where(missing2[:, None], 0, d2)
        score = total + self.tiebreak[None, :]
        pred = score.argmin(axis=1)
        return [METER_NAMES[i] for i in pred], total.min(axis=1), total

    # -- single verse -------------------------------------------------------
    def classify(self, hemistich1: str, hemistich2: str = "") -> dict:
        p1, p2 = scan(hemistich1), (scan(hemistich2) if hemistich2 else "")
        preds, dist, total = self.classify_patterns([p1], [p2])
        ranking = sorted(zip(METER_NAMES, total[0].tolist()), key=lambda x: x[1])
        return {"meter": preds[0], "distance": int(dist[0]), "patterns": (p1, p2),
                "ranking": ranking[:3]}


def verify(hemistich: str, meter: str) -> dict:
    """Is this hemistich valid in `meter`? Returns distance to the closest template."""
    p = scan(hemistich)
    best = min(ALL_PATTERNS[meter], key=lambda t: Levenshtein.distance(p, t))
    d = Levenshtein.distance(p, best)
    return {"valid": d == 0, "distance": d, "pattern": p, "nearest_template": best}

"""
The 16 classical Arabic meters (buḥūr) as sequences of feet (tafāʿīl).

Each foot position lists its allowed realizations as 1/0 strings
(1 = mutaḥarrik, 0 = sākin). Variants come from the standard ziḥāfāt
(optional changes to a foot's second-position sākin, e.g. khabn, qabḍ,
ṭayy) and ʿilal (changes allowed only in the last foot, the ʿarūḍ/ḍarb,
e.g. ḥadhf, qaṭʿ, qaṣr).

`hemistich_patterns(meter)` expands every allowed combination into the
set of concrete 1/0 strings a correct hemistich of that meter can have.
"""
from __future__ import annotations

from itertools import product

# ---- Feet ---------------------------------------------------------------
# name: (canonical, [variants...])
FAULUN = ["11010", "1101"]                         # فعولن, فعولُ (qabḍ)
MAFAILUN = ["1101010", "110110", "110101"]         # مفاعيلن, مفاعلن (qabḍ), مفاعيلُ (kaff)
FAILUN = ["10110", "1110"]                         # فاعلن, فعِلن (khabn)
MUSTAFILUN = ["1010110", "110110", "101110", "11110"]  # مستفعلن, متفعلن, مستعلن, متعلن
FAILATUN = ["1011010", "111010", "101101", "11101"]    # فاعلاتن, فعلاتن, فاعلاتُ, فعلاتُ
MUTAFAILUN = ["1110110", "1010110"]                # متفاعلن, متْفاعلن (iḍmār)
MUFAALATUN = ["1101110", "1101010"]                # مفاعلَتن, مفاعلْتن (ʿaṣb)
MAFULATU = ["1010101", "101101", "110101"]         # مفعولاتُ, مفعلاتُ (ṭayy), معولاتُ (khabn)
MUSTAF_LUN = ["1010110", "110110"]                 # مستفعِ لن (separated form, khafīf/mujtathth)

# Meter name (Arabic) -> list of hemistich forms; each form is a list of foot positions.
METERS: dict[str, list[list[list[str]]]] = {
    "الطويل": [
        [FAULUN, MAFAILUN, FAULUN, ["110110", "1101010", "11010"]],
    ],
    "المديد": [
        [FAILATUN, FAILUN, ["1011010", "111010", "10110", "1110", "1010", "101100"]],
    ],
    "البسيط": [
        [MUSTAFILUN, FAILUN, MUSTAFILUN, ["1110", "1010", "10110"]],
        # majzūʾ
        [MUSTAFILUN, FAILUN, ["1010110", "110110", "101010", "10101100", "101110"]],
    ],
    "الوافر": [
        [MUFAALATUN, MUFAALATUN, ["11010"]],
        # majzūʾ
        [MUFAALATUN, ["1101110", "1101010"]],
    ],
    "الكامل": [
        [MUTAFAILUN, MUTAFAILUN, ["1110110", "1010110", "111010", "101010", "1110", "1010"]],
        # majzūʾ (incl. tadhyīl and tarfīl)
        [MUTAFAILUN, ["1110110", "1010110", "111010", "101010",
                      "11101100", "10101100", "111011010", "101011010"]],
    ],
    "الهزج": [
        [MAFAILUN, ["1101010", "110101", "11010"]],
    ],
    "الرجز": [
        [MUSTAFILUN, MUSTAFILUN, MUSTAFILUN + ["101010", "11010"]],
        # majzūʾ
        [MUSTAFILUN, MUSTAFILUN + ["101010", "11010"]],
    ],
    "الرمل": [
        [FAILATUN, FAILATUN, ["10110", "1110", "101100"]],
        [FAILATUN, FAILATUN, ["1011010", "111010"]],
        # majzūʾ
        [FAILATUN, ["1011010", "111010", "10110", "1110", "10110100", "1011010"]],
    ],
    "السريع": [
        [MUSTAFILUN, MUSTAFILUN, ["10110", "1110", "101100", "1010"]],
    ],
    "المنسرح": [
        [MUSTAFILUN, MAFULATU, ["101110", "1010110", "110110", "11110", "101010"]],
    ],
    "الخفيف": [
        [FAILATUN + ["101010"], MUSTAF_LUN, ["1011010", "111010", "101010", "10110", "1110"]],
        # majzūʾ
        [FAILATUN, ["1010110", "110110", "11010"]],
    ],
    "المضارع": [
        [["110101", "110110"], ["1011010"]],
    ],
    "المقتضب": [
        [["101101", "110101"], ["101110"]],
    ],
    "المجتث": [
        [MUSTAF_LUN, ["1011010", "111010", "101010"]],
    ],
    "المتقارب": [
        [FAULUN, FAULUN, FAULUN, ["11010", "1101", "110", "1100"]],
        # majzūʾ
        [FAULUN, FAULUN, ["11010", "110", "1100"]],
    ],
    "المتدارك": [
        [FAILUN + ["1010"], FAILUN + ["1010"], FAILUN + ["1010"], ["10110", "1110", "1010", "101100"]],
        # majzūʾ
        [FAILUN + ["1010"], FAILUN + ["1010"], ["10110", "1110", "1010", "101100"]],
    ],
}

ENGLISH = {
    "الطويل": "tawil", "المديد": "madid", "البسيط": "basit", "الوافر": "wafir",
    "الكامل": "kamil", "الهزج": "hazaj", "الرجز": "rajaz", "الرمل": "ramal",
    "السريع": "sari", "المنسرح": "munsarih", "الخفيف": "khafif", "المضارع": "mudari",
    "المقتضب": "muqtadab", "المجتث": "mujtathth", "المتقارب": "mutaqarib", "المتدارك": "mutadarik",
}


def hemistich_patterns(meter: str) -> set[str]:
    pats: set[str] = set()
    for form in METERS[meter]:
        for combo in product(*form):
            pats.add("".join(combo))
    return pats


ALL_PATTERNS: dict[str, set[str]] = {m: hemistich_patterns(m) for m in METERS}

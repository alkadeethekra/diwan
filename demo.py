"""Interview demo: python demo.py"""
import sys

from diwan import ENGLISH, MeterClassifier, scan, verify

sys.stdout.reconfigure(encoding="utf-8")  # Arabic output in the Windows console


def show(title):
    print(f"\n=== {title} ===")


show("1. Scan a hemistich into mutaharrik (1) / sakin (0)")
h1 = "قِفا نَبكِ مِن ذِكرى حَبيبٍ وَمَنزِلِ"
h2 = "بِسِقطِ اللِوى بَينَ الدَخولِ فَحَومَلِ"
print(h1)
print(scan(h1), " ->  fa'ulun mafa'ilun fa'ulun mafa'ilun")

show("2. Classify the full verse (Imru' al-Qays)")
r = MeterClassifier().classify(h1, h2)
print("meter:", ENGLISH[r["meter"]], "| distance:", r["distance"])
print("top 3:", [(ENGLISH[m], d) for m, d in r["ranking"]])

show("3. Verify LLM-style revisions against al-Tawil")
for label, v in [("original", h1),
                 ("revision A (one vowel lengthened)", "قِفوا نَبكي مِن ذِكرى حَبيبٍ وَمَنزِلِ"),
                 ("revision B (extra word added)", "قِفا نَبكِ مِن ذِكرى حَبيبٍ وَمَنزِلٍ قَديمِ")]:
    out = verify(v, "الطويل")
    status = "PASS" if out["valid"] else f"FAIL (edit distance {out['distance']})"
    print(f"{label:36s} {status}")
    if not out["valid"]:
        print(f"{'':36s} got     {out['pattern']}")
        print(f"{'':36s} nearest {out['nearest_template']}")

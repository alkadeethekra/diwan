"""Run: python -m pytest tests -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diwan import MeterClassifier, scan, verify  # noqa: E402

VERSES = [  # (hemistich 1, hemistich 2, meter)
    ("قِفا نَبكِ مِن ذِكرى حَبيبٍ وَمَنزِلِ", "بِسِقطِ اللِوى بَينَ الدَخولِ فَحَومَلِ", "الطويل"),      # Imruʾ al-Qays
    ("هَل غادَرَ الشُعَراءُ مِن مُتَرَدَّمِ", "أَم هَل عَرَفتَ الدارَ بَعدَ تَوَهُّمِ", "الكامل"),        # ʿAntara
    ("الخَيلُ وَاللَيلُ وَالبَيداءُ تَعرِفُني", "وَالسَيفُ وَالرُمحُ وَالقِرطاسُ وَالقَلَمُ", "البسيط"),  # al-Mutanabbī
    ("إِذا لَم تَستَطِع شَيئاً فَدَعهُ", "وَجاوِزهُ إِلى ما تَستَطيعُ", "الوافر"),                   # ʿAmr b. Maʿdīkarib
    ("إِذا الشَعبُ يَوماً أَرادَ الحَياةَ", "فَلا بُدَّ أَن يَستَجيبَ القَدَر", "المتقارب"),          # al-Shābbī
    ("يا راكِباً بَلِّغ ذَوي حِلفِنا", "مَن كانَ مِن كِندَةَ أَو وائِلِ", "السريع"),                 # ʿAmr b. Qamīʾa
]


def test_scan_tawil_exact():
    # faʿūlun mafāʿīlun faʿūlun mafāʿilun
    assert scan(VERSES[0][0]) == "11010" + "1101010" + "11010" + "110110"


def test_scan_kamil_exact():
    # mutfāʿilun mutafāʿilun mutafāʿilun
    assert scan(VERSES[1][0]) == "1010110" + "1110110" + "1110110"


def test_definite_article_and_wasl():
    assert scan("وَالسَيفُ") == scan("وَسْسَيفُ")       # sun letter assimilates the lām
    assert scan("فَكَفاها وَاِستَقَلَّ بِها").startswith("1110101")


def test_classifier_on_famous_verses():
    clf = MeterClassifier()
    for h1, h2, meter in VERSES:
        assert clf.classify(h1, h2)["meter"] == meter, (h1, meter)


def test_verifier():
    assert verify(VERSES[0][0], "الطويل")["valid"]
    assert not verify(VERSES[0][0], "الكامل")["valid"]

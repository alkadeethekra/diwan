"""
Arabic prosody scanner (ʿarūḍ).

Converts a (partially) diacritized Arabic hemistich into its prosodic
pattern: a string of '1' (mutaḥarrik, a letter carrying a short vowel)
and '0' (sākin, a letter with no vowel, including long-vowel letters).

Pipeline
--------
1. Tokenize each word into units: (letter, set of diacritic marks).
2. Apply "arudi writing" rules (الكتابة العروضية): write what is
   pronounced, drop what is not.
     - shadda doubles a letter  (sākin + mutaḥarrik)
     - tanwīn adds a sākin nūn
     - hamzat al-waṣl and the lām of the definite article drop in
       connected speech (sun letters assimilate the lām)
     - silent letters are removed (alif after wāw al-jamāʿa, the wāw of
       ʿAmr / ulāʾika, the tanwīn-fatḥ alif)
     - hidden long vowels are restored (هذا → هاذا, الله → اللاه, ...)
3. Infer missing diacritics with orthographic heuristics, because
   real corpora are only partially diacritized (sukūn and the fatḥa
   before alif are usually omitted).
4. Resolve junctions between words (two sākins meeting: a long vowel
   shortens, a sākin consonant takes a helping vowel).
5. Ishbāʿ: a final short vowel at the end of a hemistich is lengthened.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# --- Unicode --------------------------------------------------------------
FATHA, DAMMA, KASRA = "َ", "ُ", "ِ"
FATHATAN, DAMMATAN, KASRATAN = "ً", "ٌ", "ٍ"
SHADDA, SUKUN = "ّ", "ْ"
DAGGER_ALIF = "ٰ"          # superscript alif, e.g. هٰذا
MADDA = "ٓ"
TATWEEL = "ـ"

SHORT_VOWELS = {FATHA, DAMMA, KASRA}
TANWIN = {FATHATAN, DAMMATAN, KASRATAN}
MARKS = SHORT_VOWELS | TANWIN | {SHADDA, SUKUN, DAGGER_ALIF, MADDA}

ALIF, ALIF_MAQSURA, WAW, YA = "ا", "ى", "و", "ي"
LONG_A = {ALIF, ALIF_MAQSURA}
WEAK = {ALIF, ALIF_MAQSURA, WAW, YA}
# Letters that assimilate the lām of the definite article.
SUN_LETTERS = set("تثدذرزسشصضطظلن")
ARABIC_LETTER = re.compile(r"[ء-يٱ]")


@dataclass
class Unit:
    ch: str
    marks: set = field(default_factory=set)

    @property
    def vowel(self):
        v = self.marks & SHORT_VOWELS
        return next(iter(v)) if v else None

    @property
    def marked(self) -> bool:
        return bool(self.marks & (SHORT_VOWELS | TANWIN | {SHADDA, SUKUN}))


# --- 1. Tokenization ------------------------------------------------------
def tokenize_word(word: str) -> list[Unit]:
    units: list[Unit] = []
    for ch in word.replace(TATWEEL, ""):
        if ch in MARKS:
            if units:
                units[-1].marks.add(ch)
        elif ARABIC_LETTER.match(ch):
            if ch == "ٱ":          # alif waṣla ٱ
                ch = ALIF
            if ch == "آ":               # madda: hamza + fatha + long alif
                units.append(Unit("ء", {FATHA}))
                units.append(Unit(ALIF))
                continue
            units.append(Unit(ch))
    # A dagger alif is a hidden long "ā": make it an explicit alif.
    out: list[Unit] = []
    for u in units:
        has_dagger = DAGGER_ALIF in u.marks
        u.marks.discard(DAGGER_ALIF)
        out.append(u)
        if has_dagger:
            if u.vowel is None and not (u.marks & TANWIN):
                u.marks.add(FATHA)
            out.append(Unit(ALIF))
    return out


def strip(units: list[Unit]) -> str:
    return "".join(u.ch for u in units)


# --- 2. Arudi writing: spelling exceptions --------------------------------
# Words whose written form hides a long vowel.
# Words whose written form hides a long vowel: word -> index of the letter
# that the hidden alif follows (هذا = hā-dhā: after ه, index 0).
HIDDEN_ALIF = {
    "هذا": 0, "هذه": 0, "هذي": 0, "هذان": 0, "هذين": 0, "هؤلاء": 0,
    "ذلك": 0, "ذلكم": 0, "ذلكما": 0, "لكن": 0, "لكنه": 0, "لكنها": 0,
    "لكنني": 0, "لكنما": 0, "الرحمن": 4, "إله": 1,
}
PROCLITICS = ["", "و", "ف", "ب", "ك", "ل", "وب", "فب", "ول", "فل", "وك", "فك", "أ", "أف", "أو"]


def apply_spelling_rules(units: list[Unit]) -> list[Unit]:
    s = strip(units)

    # Hidden long alif (هذا → هاذا). Insert after the given letter index,
    # allowing for a leading proclitic (وهذا, فذلك, ...).
    for p in ("", "و", "ف", "ب", "ك", "ل"):
        if s.startswith(p) and s[len(p):] in HIDDEN_ALIF:
            k = len(p) + HIDDEN_ALIF[s[len(p):]]
            if k < len(units) and not (k + 1 < len(units) and units[k + 1].ch == ALIF):
                if units[k].vowel is None:
                    units[k].marks.add(FATHA)
                units.insert(k + 1, Unit(ALIF))
            s = strip(units)
            break

    # Allah: ...لله → ...للاه
    if s.endswith("لله") and len(s) >= 3:
        i = len(units) - 1
        units[i - 1].marks.add(FATHA)
        units.insert(i, Unit(ALIF))
        s = strip(units)

    # Silent wāw: عمرو, أولئك, أولو, أولي, أولات
    if s in ("عمرو", "عمروا"):
        units = [u for i, u in enumerate(units) if not (i == 3 and u.ch == WAW)]
    for p in ("", "و", "ف", "ل", "ب"):
        if s.startswith(p + "أول") and s[len(p) + 3:len(p) + 4] in ("ئ", "و", "ي", "ا") and len(s) - len(p) <= 6:
            del units[len(p) + 2]
            s = strip(units)
            break

    # Silent alif of مائة
    if "مائة" in s or "مائت" in s:
        i = s.find("مائ")
        del units[i + 1]
        s = strip(units)

    # Alif after wāw al-jamāʿa (قالوا, كتبوا) is silent.
    if len(units) > 2 and units[-1].ch == ALIF and units[-2].ch == WAW and not units[-1].marked:
        units = units[:-1]

    # Tanwīn al-fatḥ written on the letter before a carrier alif / yāʾ:
    # كتاباً → the alif is not pronounced (the tanwīn supplies the -an).
    if len(units) >= 2 and units[-1].ch in LONG_A and not units[-1].marked and FATHATAN in units[-2].marks:
        units = units[:-1]
    # ...and when the tanwīn mark sits on the alif itself (كتابًا written كتاباً with mark on ا)
    if len(units) >= 2 and units[-1].ch == ALIF and FATHATAN in units[-1].marks:
        units[-2].marks.add(FATHATAN)
        units = units[:-1]
    return units


# --- 3. Definite article and hamzat al-waṣl -------------------------------
@dataclass
class Word:
    units: list[Unit]
    wasl: bool = False  # word began with a dropped hamzat al-waṣl


def handle_wasl(units: list[Unit], hemistich_initial: bool) -> Word:
    s = strip(units)

    # Definite article, possibly after a proclitic: (و|ف|ب|ك|ل)?ال
    for p in sorted(PROCLITICS, key=len, reverse=True):
        if s.startswith(p + "ال") and len(s) > len(p) + 3:
            k = len(p)
            lam = k + 1
            nxt = units[lam + 1]
            if nxt.ch in SUN_LETTERS or SHADDA in nxt.marks:
                nxt.marks.add(SHADDA)           # assimilated: الشمس → aš-šams
                drop = {lam}
            else:
                units[lam].marks = {SUKUN}      # moon letter: al-qamar
                drop = set()
            if k == 0 and hemistich_initial:
                units[k] = Unit("ء", {FATHA})   # pronounced at start of speech
                wasl = False
            else:
                drop.add(k)
                wasl = (k == 0)
            units = [u for i, u in enumerate(units) if i not in drop]
            return Word(units, wasl=wasl)

    # للحق = لِ + (ا)لحق: the alif is already dropped in writing.
    if s.startswith("لل") and len(s) > 3:
        nxt = units[2]
        if nxt.ch in SUN_LETTERS or SHADDA in nxt.marks:
            nxt.marks.add(SHADDA)
            units = [units[0]] + units[2:]
        else:
            units[1].marks = {SUKUN}
        if units[0].vowel is None:
            units[0].marks.add(KASRA)
        return Word(units)

    # Waṣl after a proclitic: وَاِستَقَلَّ, فَاِبتُزَّ -> wa-staqalla, fa-btuzza
    if (len(units) > 3 and units[0].ch in "وف" and units[0].vowel in (FATHA, None)
            and units[1].ch == ALIF and units[1].vowel in (KASRA, DAMMA)
            and units[2].ch not in WEAK and units[2].vowel is None and SHADDA not in units[2].marks):
        if units[0].vowel is None:
            units[0].marks.add(FATHA)
        units[2].marks.add(SUKUN)
        return Word([units[0]] + units[2:])

    # Other waṣl words: ابن, اسم, امرؤ, verb forms VII–X (انتهى, استقام)
    if (len(units) > 2 and units[0].ch == ALIF and units[0].vowel != FATHA
            and SHADDA not in units[0].marks and units[1].ch not in WEAK and units[1].vowel is None):
        if hemistich_initial:
            units[0] = Unit("ء", {units[0].vowel or KASRA})
            return Word(units)
        if not units[1].marked:
            units[1].marks.add(SUKUN)
        return Word(units[1:], wasl=True)
    return Word(units)


# --- 4. Letter states (with diacritic inference) -------------------------
def weak_is_long(units: list[Unit], i: int) -> bool:
    """Is the unmarked wāw/yāʾ at position i a long vowel (vs. a consonant)?"""
    u = units[i]
    if i == 0:
        return False
    prev = units[i - 1]
    nxt = units[i + 1] if i + 1 < len(units) else None
    if nxt is not None and nxt.ch in WEAK and not nxt.marked and (nxt.ch in LONG_A or i + 1 == len(units) - 1):
        return False                        # ذَوِي, رَوَى: this one is a consonant
    if prev.vowel == (DAMMA if u.ch == WAW else KASRA):
        return True
    if prev.vowel == FATHA or SUKUN in prev.marks:
        return False                        # diphthong (بَيْت) or consonant after sukūn
    if prev.ch in WEAK and not prev.marked:
        return False
    return True                             # unmarked previous letter: assume long vowel


def word_states(units: list[Unit], wasl: bool) -> list[str]:
    n = len(units)
    long_weak = [u.ch in (WAW, YA) and not u.marked and weak_is_long(units, i) for i, u in enumerate(units)]
    states: list[str] = []
    for i, u in enumerate(units):
        nxt = units[i + 1] if i + 1 < n else None
        if u.ch in LONG_A and (i > 0 or not (u.marks & (SHORT_VOWELS | TANWIN | {SHADDA}))):
            if i == 0:
                states.append("1")          # word-initial alif is a hamza seat
            else:
                states.append("0")
            continue
        if SHADDA in u.marks:
            states += ["0", "1"]
            if u.marks & TANWIN:
                states.append("0")
            continue
        if u.marks & TANWIN:
            states += ["1", "0"]
            continue
        if u.vowel:
            states.append("1")
            continue
        if SUKUN in u.marks:
            states.append("0")
            continue
        # ---- unmarked letter: infer ----
        if u.ch in (WAW, YA):
            states.append("0" if long_weak[i] else ("1" if i == 0 or (states and states[-1] == "0") or
                                                    (nxt is not None and nxt.ch in WEAK) else "0"))
            continue
        if i == 0 and not wasl:
            states.append("1")              # a word cannot begin with sākin
        elif i == 1 and u.ch in "أإ" and units[0].ch in "وفبكل" and units[0].vowel:
            states.append("1")              # hamza after a proclitic: وَأَتى
        elif nxt is not None and ((nxt.ch in LONG_A and SHADDA not in nxt.marks) or (nxt.ch in (WAW, YA) and long_weak[i + 1])):
            states.append("1")              # letter before a long vowel carries its vowel
        elif i == n - 1:
            states.append("0")              # unmarked final letter: pausal sukūn
        elif states and states[-1] == "0":
            states.append("1")              # avoid two sākins inside a word
        else:
            states.append("0")
    return states


# --- 5. Hemistich-level scan ---------------------------------------------
def scan(hemistich: str) -> str:
    """Return the 1/0 prosodic pattern of a hemistich."""
    words = [w for w in re.split(r"\s+", hemistich.strip()) if ARABIC_LETTER.search(w)]
    pattern: list[str] = []
    last_kind = None                        # 'long' | 'cons' | 'mov'
    for wi, raw in enumerate(words):
        units = apply_spelling_rules(tokenize_word(raw))
        if not units:
            continue
        word = handle_wasl(units, hemistich_initial=(wi == 0))
        st = word_states(word.units, word.wasl)
        if not st:
            continue
        # Junction: two sākins meet across the word boundary.
        if st[0] == "0" and pattern and pattern[-1] == "0":
            if last_kind == "long":
                pattern.pop()                # فِي الدار → fid-dār
            else:
                pattern[-1] = "1"            # مِنْ الْ → mina l-
        pattern += st
        lu = word.units[-1]
        last_kind = "long" if (lu.ch in WEAK and st[-1] == "0" and not (lu.marks & ({SUKUN, SHADDA} | TANWIN))
                               and len(word.units) > 1) else ("cons" if st[-1] == "0" else "mov")
    if pattern and pattern[-1] == "1":
        pattern.append("0")                  # ishbāʿ: final vowel is lengthened
    return "".join(pattern)

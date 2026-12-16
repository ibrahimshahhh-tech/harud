"""Kashlish (romanized Kashmiri, typed like Hinglish) -> Kashmiri Perso-Arabic script.

Data-driven: every word in our Kashmiri corpora is romanized with fixed rules into a loose key; what a person types
is reduced the same way and looked up. Ties are broken by how close the full romanization is to what was typed, then
by corpus frequency. Unknown words fall back to letter-by-letter rules. Build once: python -I prep/kashlish.py build
Use: from kashlish import to_kashmiri; to_kashmiri("Ibrahim chu wariya asal ladka")
"""
import collections, glob, json, os, re, sys, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX = os.path.join(HERE, "kashlish_index.json")

# ---- Kashmiri script -> loose Latin (how people type it) ----
CONS = {"ب": "b", "پ": "p", "ت": "t", "ٹ": "t", "ث": "s", "ج": "j", "چ": "ch", "ح": "h", "خ": "kh", "د": "d", "ڈ": "d",
        "ذ": "z", "ر": "r", "ڑ": "d", "ز": "z", "ژ": "ts", "س": "s", "ش": "sh", "ص": "s", "ض": "z", "ط": "t", "ظ": "z",
        "ع": "", "غ": "gh", "ف": "f", "ق": "k", "ک": "k", "گ": "g", "ل": "l", "م": "m", "ن": "n", "ں": "n", "ء": "",
        "ھ": "h", "ہ": "h", "ۂ": "h", "ة": "h"}
VOW = {"ا": "a", "آ": "aa", "ٲ": "a", "أ": "a", "إ": "i", "و": "w", "ۄ": "o", "ۆ": "o", "ۍ": "i", "ی": "y", "ي": "y",
       "ے": "e", "ێ": "e", "ٚ": "e", "َ": "a", "ِ": "i", "ُ": "u", "ٕ": "a", "ٖ": "i", "ٗ": "u", "ٔ": "a", "ٓ": "", "ٛ": "",
       "ٟ": "", "ٍ": "", "ّ": "", "ْ": ""}


def romanize(word):
    out = []
    for i, ch in enumerate(word):
        if ch in CONS:
            r = CONS[ch]
            if ch == "ھ" and out and out[-1] in ("ch", "t", "d", "p", "k", "g", "b", "j"):
                r = "h"  # aspirate: چھ -> chh, تھ -> th
            if ch in ("ہ", "ۂ") and all(unicodedata.category(c) == "Mn" for c in word[i + 1:]):
                r = "" if word[i + 1:] else "a"  # final he is a vowel: bare -> a (لڑکہ ladka); with a mark, the mark decides (کتہِ kati)
            out.append(r)
        elif ch in VOW:
            v = VOW[ch]
            if ch == "و":
                v = "w" if i == 0 else "u"
            if ch == "ی":
                v = "y" if i == 0 else "i"
            out.append(v)
    return "".join(out)


def key(latin):
    """Loose consonant skeleton: what survives inconsistent vowel spelling."""
    s = latin.lower()
    s = re.sub(r"[^a-z]", "", s)
    for a, b in (("chh", "ch"), ("kh", "K"), ("gh", "G"), ("sh", "S"), ("ch", "C"), ("ts", "T"), ("th", "t"), ("dh", "d"),
                 ("ph", "f"), ("bh", "b"), ("q", "k"), ("v", "w"), ("x", "ks"), ("c", "k")):
        s = s.replace(a, b)
    s = re.sub(r"[aeiouyh]", "", s)          # vowels and soft h carry no reliable signal in typed Kashlish
    s = re.sub(r"(.)\1+", r"\1", s)          # doubled letters
    return s


def vowel_shape(latin):
    s = re.sub(r"[^a-z]", "", latin.lower())
    s = re.sub(r"(.)\1+", r"\1", s)
    return s


def ed(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


# ---- letter-by-letter fallback (Latin -> Kashmiri) ----
FALLBACK = [("chh", "چھ"), ("aa", "ا"), ("ee", "ی"), ("oo", "و"), ("kh", "خ"), ("gh", "غ"), ("sh", "ش"), ("ch", "چ"),
            ("ts", "ژ"), ("th", "تھ"), ("ph", "پھ"), ("bh", "بھ"), ("dh", "دھ"), ("a", ""), ("b", "ب"), ("c", "ک"),
            ("d", "د"), ("e", "ے"), ("f", "ف"), ("g", "گ"), ("h", "ہ"), ("i", "ِ"), ("j", "ج"), ("k", "ک"),
            ("l", "ل"), ("m", "م"), ("n", "ن"), ("o", "و"), ("p", "پ"), ("q", "ق"), ("r", "ر"), ("s", "س"),
            ("t", "ت"), ("u", "ُ"), ("v", "و"), ("w", "و"), ("x", "کس"), ("y", "ی"), ("z", "ز")]


def letters(word):
    w = word.lower(); out = []; i = 0
    while i < len(w):
        for a, b in FALLBACK:
            if w.startswith(a, i):
                if a == "a" and i == 0: b = "ا"
                elif a == "a" and i == len(w) - 1: b = "ہ"
                elif a == "i" and i == 0: b = "اِ"
                elif a == "i" and i == len(w) - 1: b = "ی"
                elif a == "u" and i == 0: b = "اُ"
                elif a == "u" and i == len(w) - 1: b = "ُ"
                elif a == "e" and i == 0: b = "اے"
                out.append(b); i += len(a); break
        else:
            out.append(w[i]); i += 1
    return "".join(out)


# ---- index build / lookup ----
def build():
    root = os.path.dirname(HERE)
    texts = []
    try:
        import pyarrow.parquet as pq
        for f in glob.glob(os.path.join(root, "data", "*snac*.parquet")):
            texts += [t for t in pq.read_table(f, columns=["text"]).column("text").to_pylist() if t]
    except Exception as e:
        print("parquet skipped:", e)
    for f in glob.glob(os.path.join(root, "data", "filelists", "*.txt")):
        for line in open(f, encoding="utf-8"):
            if "|" in line:
                texts.append(line.rstrip("\n").split("|", 1)[1])
    freq = collections.Counter()
    for t in texts:
        for w in re.findall(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]+", unicodedata.normalize("NFC", t)):
            freq[w] += 1
    idx = collections.defaultdict(list)
    for w, n in freq.items():
        lat = romanize(w); k = key(lat)
        if k:
            idx[k].append([w, lat, n])
    for k in idx:
        idx[k].sort(key=lambda x: -x[2]); idx[k] = idx[k][:300]
    json.dump(idx, open(INDEX, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(texts)} sentences, {len(freq)} distinct words, {len(idx)} keys -> {INDEX}")


_IDX = None


def _index():
    global _IDX
    if _IDX is None:
        _IDX = json.load(open(INDEX, encoding="utf-8")) if os.path.exists(INDEX) else {}
    return _IDX


def word_to_kashmiri(word):
    """Returns (kashmiri, source) where source is 'corpus' or 'letters'."""
    cands = _index().get(key(word), [])
    if cands:
        shape = vowel_shape(word)
        best = min(cands, key=lambda c: (ed(shape, vowel_shape(c[1])) / max(1, len(shape)), -c[2]))
        if ed(shape, vowel_shape(best[1])) <= max(2, len(shape) // 2):
            return best[0], "corpus"
    return letters(word), "letters"


def to_kashmiri(text):
    """Convert every Latin-script word; Kashmiri-script words and punctuation pass through."""
    out, report = [], []
    for tok in re.findall(r"[A-Za-z']+|[^A-Za-z']+", text):
        if re.match(r"[A-Za-z]", tok):
            k, src = word_to_kashmiri(tok.replace("'", ""))
            out.append(k); report.append({"in": tok, "out": k, "from": src})
        else:
            out.append(tok)
    return "".join(out), report


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        build()
    else:
        for s in sys.argv[1:] or ["Ibrahim chu wariya asal ladka", "aaz chu sonuk nirkh", "tuhi kati chiv"]:
            k, rep = to_kashmiri(s)
            print(s, "->", k); print("   ", [(r["in"], r["out"], r["from"]) for r in rep])

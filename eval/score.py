"""Score TTS systems on eval/testA + testB.

Inputs: hyp_<system>.tsv files (uid \t ASR text, from kaggle/asr_eval) in a folder, and the WAVs in
kaggle/eval_ds/wavs/<system>/ (same uids). "real" is the recorded RASA audio = the floor.
Per system and set: CER, WER (both after the same normalize() + punctuation strip on ref and hyp),
speaker similarity to the real clip (Resemblyzer cosine), duration ratio vs real (median).
usage: python -I eval/score.py <hyp_dir> [wav_root]
"""
import glob, os, re, sys, statistics as st, unicodedata

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "prep"))
from normalize import normalize

hyp_dir = sys.argv[1]
wav_root = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "kaggle", "eval_ds", "wavs")
PUNCT = re.compile(r"[.,?!:;\-]")


def clean(t):
    n = normalize(t)
    t = n if n is not None else t
    return " ".join(PUNCT.sub(" ", t).split())


def skel(t):  # consonant skeleton: drop combining vowel marks (Mn), which the ASR gets wrong even on real audio
    return "".join(ch for ch in t if unicodedata.category(ch) != "Mn")


def ed(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


ref, cat = {}, {}
for name in ("testA", "testB"):
    for line in open(os.path.join(ROOT, "eval", f"{name}.tsv"), encoding="utf-8"):
        uid, _, c, text = line.rstrip("\n").split("\t", 3)
        ref[uid] = clean(text); cat[uid] = c

from resemblyzer import VoiceEncoder, preprocess_wav
import soundfile as sf
enc = VoiceEncoder(verbose=False)
emb_cache, dur_cache = {}, {}


def emb(path):
    if path not in emb_cache:
        emb_cache[path] = enc.embed_utterance(preprocess_wav(path))
    return emb_cache[path]


def dur(path):
    if path not in dur_cache:
        dur_cache[path] = sf.info(path).duration
    return dur_cache[path]


systems = sorted(os.path.basename(p)[4:-4] for p in glob.glob(os.path.join(hyp_dir, "hyp_*.tsv")))
systems = ["real"] + [s for s in systems if s != "real"] if "real" in systems else systems
print(f"{'system':<14}{'set':<4}{'n':>4}{'CER%':>8}{'WER%':>8}{'skCER%':>8}{'spk_sim':>9}{'dur_ratio':>10}{'fail':>6}")
rows_out = []
for s in systems:
    hyp = dict(l.rstrip("\n").split("\t", 1) if "\t" in l else (l.strip(), "") for l in open(os.path.join(hyp_dir, f"hyp_{s}.tsv"), encoding="utf-8"))
    for set_ in ("A", "B"):
        uids = sorted(u for u in ref if u.startswith(set_))
        ce = cn = we = wn = se = sn = 0; sims, ratios, fail = [], [], 0
        for u in uids:
            w = os.path.join(wav_root, s, f"{u}.wav")
            if u not in hyp or not os.path.exists(w):
                fail += 1; ce += len(ref[u]); cn += len(ref[u]); se += len(skel(ref[u])); sn += len(skel(ref[u])); we += len(ref[u].split()); wn += len(ref[u].split()); continue
            h = clean(hyp[u])
            ce += ed(ref[u], h); cn += len(ref[u]); se += ed(skel(ref[u]), skel(h)); sn += len(skel(ref[u])); we += ed(ref[u].split(), h.split()); wn += len(ref[u].split())
            real = os.path.join(wav_root, "real", f"{u}.wav")
            if s != "real":
                sims.append(float(emb(w) @ emb(real))); ratios.append(dur(w) / dur(real))
            rows_out.append((s, u, cat[u], ed(ref[u], h) / max(1, len(ref[u])), h))
        sim = f"{st.mean(sims):.3f}" if sims else "-"
        rat = f"{st.median(ratios):.2f}" if ratios else "-"
        print(f"{s:<14}{set_:<4}{len(uids):>4}{100*ce/cn:>8.1f}{100*we/wn:>8.1f}{100*se/sn:>8.1f}{sim:>9}{rat:>10}{fail:>6}")
with open(os.path.join(hyp_dir, "per_utt.tsv"), "w", encoding="utf-8") as fh:
    fh.write("system\tuid\tcategory\tcer\thyp\n")
    for r in rows_out:
        fh.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]:.3f}\t{r[4]}\n")

// Kashlish (romanized Kashmiri) -> Kashmiri script, in the browser. Port of prep/kashlish.py; uses the same word index.
let IDX = null;
export async function loadIndex(url = "lib/kashlish_index.json") { if (!IDX) IDX = await (await fetch(url)).json(); return IDX; }
const PAIRS = [["chh","ch"],["kh","K"],["gh","G"],["sh","S"],["ch","C"],["ts","T"],["th","t"],["dh","d"],["ph","f"],["bh","b"],["q","k"],["v","w"],["x","ks"],["c","k"]];
export function key(latin) {
  let s = latin.toLowerCase().replace(/[^a-z]/g, "");
  for (const [a, b] of PAIRS) s = s.split(a).join(b);
  return s.replace(/[aeiouyh]/g, "").replace(/(.)\1+/g, "$1");
}
const shape = l => l.toLowerCase().replace(/[^a-z]/g, "").replace(/(.)\1+/g, "$1");
function ed(a, b) { let prev = [...Array(b.length + 1).keys()];
  for (let i = 1; i <= a.length; i++) { const cur = [i];
    for (let j = 1; j <= b.length; j++) cur.push(Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] !== b[j - 1] ? 1 : 0)));
    prev = cur; }
  return prev[b.length]; }
const FALLBACK = [["chh","چھ"],["aa","ا"],["ee","ی"],["oo","و"],["kh","خ"],["gh","غ"],["sh","ش"],["ch","چ"],["ts","ژ"],["th","تھ"],["ph","پھ"],["bh","بھ"],["dh","دھ"],
  ["a",""],["b","ب"],["c","ک"],["d","د"],["e","ے"],["f","ف"],["g","گ"],["h","ہ"],["i","ِ"],["j","ج"],["k","ک"],["l","ل"],["m","م"],["n","ن"],["o","و"],["p","پ"],
  ["q","ق"],["r","ر"],["s","س"],["t","ت"],["u","ُ"],["v","و"],["w","و"],["x","کس"],["y","ی"],["z","ز"]];
export function letters(word) { const w = word.toLowerCase(); const out = []; let i = 0;
  while (i < w.length) { let hit = false;
    for (const [a, b0] of FALLBACK) { if (w.startsWith(a, i)) { let b = b0; const last = i === w.length - 1;
        if (a === "a" && i === 0) b = "ا"; else if (a === "a" && last) b = "ہ"; else if (a === "i" && i === 0) b = "اِ"; else if (a === "i" && last) b = "ی";
        else if (a === "u" && i === 0) b = "اُ"; else if (a === "u" && last) b = "ُ"; else if (a === "e" && i === 0) b = "اے";
        out.push(b); i += a.length; hit = true; break; } }
    if (!hit) { out.push(w[i]); i++; } }
  return out.join(""); }
const OVERRIDES = {
  wular: "وُلر", lake: "جھیٖل", dal: "ڈَل", srinagar: "سریٖنگر", kashmir: "کٔشیٖر",
  harud: "ہَرُد", chinar: "چِنار", pahalgam: "پَہلگام", gulmarg: "گُلمَرگ",
  kangri: "کانگٕر", pheran: "پھیٖرن", wazwan: "وازوان", hello: "ہیلو", jenaab: "جَناب", janab: "جَناب",
};
export function wordToKashmiri(word) {
  const low = word.toLowerCase();
  if (OVERRIDES[low]) return [OVERRIDES[low], "corpus"];
  const cands = (IDX || {})[key(word)] || [];
  if (cands.length) { const sh = shape(word); let best = null, bs = null;
    for (const c of cands) { const sc = [ed(sh, shape(c[1])) / Math.max(1, sh.length), -c[2]];
      if (!bs || sc[0] < bs[0] || (sc[0] === bs[0] && sc[1] < bs[1])) { best = c; bs = sc; } }
    if (ed(sh, shape(best[1])) <= Math.max(2, Math.floor(sh.length / 2))) return [best[0], "corpus"]; }
  return [letters(word), "letters"]; }
export function toKashmiri(text) { const out = [], report = [];
  for (const tok of text.match(/[A-Za-z']+|[^A-Za-z']+/g) || []) {
    if (/^[A-Za-z]/.test(tok)) { const [k, src] = wordToKashmiri(tok.replace(/'/g, "")); out.push(k); report.push({in: tok, out: k, from: src}); }
    else out.push(tok); }
  return {kashmiri: out.join(""), words: report}; }

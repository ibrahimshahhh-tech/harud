"""Blind A/B/C listening page. Shuffles system order per sentence; the listener picks the most natural clip.
Picks are kept in localStorage and can be exported as a TSV (button) for scoring with the hidden key.
usage: python -I eval/blind_page.py out/blind  name=dir [name=dir ...]      (dirs hold <uid>.wav for testA/testB uids)
"""
import html, json, os, random, shutil, sys

out = sys.argv[1]; systems = dict(a.split("=", 1) for a in sys.argv[2:])
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.makedirs(f"{out}/clips", exist_ok=True)
rows = []
for name in ("testA.tsv", "testB.tsv"):
    for line in open(f"{ROOT}/eval/{name}", encoding="utf-8"):
        uid, _, cat, text = line.rstrip("\n").split("\t", 3); rows.append((uid, cat, text))
rng = random.Random(42); key = {}; items = []
for uid, cat, text in rows:
    avail = [(n, f"{d}/{uid}.wav") for n, d in systems.items() if os.path.exists(f"{d}/{uid}.wav")]
    if len(avail) < 2:
        continue
    rng.shuffle(avail); letters = "ABCD"[: len(avail)]; key[uid] = {}
    clips = []
    for L, (n, p) in zip(letters, avail):
        dst = f"clips/{uid}_{L}.wav"; shutil.copy(p, f"{out}/{dst}"); key[uid][L] = n; clips.append((L, dst))
    items.append((uid, cat, text, clips))
json.dump(key, open(f"{out}/key.json", "w"), indent=1)  # do not open before voting
sec = "\n".join(
    f'<section data-uid="{u}"><div class="hd"><span class="id">{u} <small>{c}</small></span><span class="ks" dir="rtl">{html.escape(t)}</span></div>'
    + "".join(f'<label><input type="radio" name="{u}" value="{L}"><b>{L}</b><audio controls preload="none" src="{d}"></audio></label>' for L, d in cl)
    + "</section>" for u, c, t, cl in items)
open(f"{out}/index.html", "w", encoding="utf-8").write(f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Blind listening test</title>
<style>
:root{{--bg:#fafaf8;--fg:#1d1d1b;--mut:#6b6b66;--line:#e2e1dc;--acc:#2f6f4f}}
@media (prefers-color-scheme:dark){{:root{{--bg:#161615;--fg:#eceae4;--mut:#9a988f;--line:#2c2b29;--acc:#7fc8a0}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0;padding:24px 16px;max-width:900px}}
h1{{font-size:22px;margin:0 0 4px}} p{{color:var(--mut);margin:0 0 18px}}
section{{border-top:1px solid var(--line);padding:14px 0}} .hd{{display:flex;gap:14px;align-items:baseline;flex-wrap:wrap;margin-bottom:8px}}
.id{{color:var(--mut);font-size:13px;min-width:70px}} .ks{{font-size:19px;font-family:"Noto Nastaliq Urdu","Geeza Pro",serif}}
label{{display:flex;align-items:center;gap:10px;padding:4px 0}} label b{{width:16px}} audio{{width:260px;height:34px}}
label:has(input:checked) b{{color:var(--acc)}} button{{font:inherit;padding:8px 14px;border:1px solid var(--line);border-radius:8px;background:none;color:var(--fg)}}
.bar{{position:sticky;top:0;background:var(--bg);padding:10px 0;display:flex;gap:12px;align-items:center;border-bottom:1px solid var(--line)}}
</style>
<h1>Which voice sounds most natural?</h1>
<p>{len(items)} sentences, {len(systems)} systems in shuffled order. Pick one per sentence by sound alone. Picks save as you go.</p>
<div class="bar"><span id="n">0 / {len(items)}</span><button onclick="exp()">Export picks (TSV)</button><button onclick="reset()">Clear</button></div>
{sec}
<script>
const K='blindpicks';let P={{}};try{{P=JSON.parse(localStorage.getItem(K)||'{{}}')}}catch(e){{}}
for(const u in P){{const r=document.querySelector(`input[name="${{u}}"][value="${{P[u]}}"]`);if(r)r.checked=true}}
function cnt(){{document.getElementById('n').textContent=Object.keys(P).length+' / {len(items)}'}}cnt()
document.addEventListener('change',e=>{{if(e.target.type==='radio'){{P[e.target.name]=e.target.value;try{{localStorage.setItem(K,JSON.stringify(P))}}catch(x){{}}cnt()}}}})
function exp(){{const t=Object.entries(P).map(([u,v])=>u+'\\t'+v).join('\\n');const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([t],{{type:'text/tab-separated-values'}}));a.download='picks.tsv';a.click()}}
function reset(){{if(!Object.keys(P).length)return;P={{}};try{{localStorage.removeItem(K)}}catch(x){{}}document.querySelectorAll('input[type=radio]').forEach(r=>r.checked=false);cnt()}}
</script>
""")
print(f"{len(items)} sentences -> {out}/index.html ; key in {out}/key.json")

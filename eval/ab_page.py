"""Short blind A/B(/C) page in one command. Each item = one sentence, one clip per system, shuffled letters.
usage: python -I eval/ab_page.py OUT_DIR LINES.tsv name=dir [name=dir ...] [--title "..."]
  LINES.tsv: id<TAB>text ; each dir holds <id>.wav. Writes OUT_DIR/index.html + key.json; score with eval/blind_score.py.
"""
import argparse, html, json, os, random, shutil

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("lines"); ap.add_argument("systems", nargs="+")
ap.add_argument("--title", default="Which sounds more natural?"); ap.add_argument("--seed", type=int, default=3)
a = ap.parse_args(); systems = dict(s.split("=", 1) for s in a.systems)
os.makedirs(f"{a.out}/clips", exist_ok=True); rng = random.Random(a.seed); key = {}; sec = []
for line in open(a.lines, encoding="utf-8"):
    if "\t" not in line:
        continue
    uid, text = line.rstrip("\n").split("\t")[0], line.rstrip("\n").split("\t")[-1]
    avail = [(n, f"{d}/{uid}.wav") for n, d in systems.items() if os.path.exists(f"{d}/{uid}.wav")]
    if len(avail) < 2:
        continue
    rng.shuffle(avail); letters = "ABCD"[: len(avail)]; key[uid] = {}
    for L, (n, p) in zip(letters, avail):
        shutil.copy(p, f"{a.out}/clips/{uid}_{L}.wav"); key[uid][L] = n
    sec.append(f'<section><div class="hd"><span class="id">{uid}</span><span class="ks" dir="rtl">{html.escape(text)}</span></div>'
               + "".join(f'<label><input type="radio" name="{uid}" value="{L}"><b>{L}</b><audio controls preload="none" src="clips/{uid}_{L}.wav"></audio></label>' for L in letters)
               + f'<label><input type="radio" name="{uid}" value="="><b>=</b> same</label></section>')
json.dump(key, open(f"{a.out}/key.json", "w"), indent=1)
open(f"{a.out}/index.html", "w", encoding="utf-8").write(f'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(a.title)}</title>
<style>:root{{--bg:#fafaf8;--fg:#1d1d1b;--mut:#6b6b66;--line:#e2e1dc;--acc:#2f6f4f}}@media (prefers-color-scheme:dark){{:root{{--bg:#161615;--fg:#eceae4;--mut:#9a988f;--line:#2c2b29;--acc:#7fc8a0}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0;padding:24px 16px;max-width:800px}}h1{{font-size:21px;margin:0 0 4px}}p{{color:var(--mut);margin:0 0 16px}}
section{{border-top:1px solid var(--line);padding:12px 0}}.hd{{display:flex;gap:14px;align-items:baseline;flex-wrap:wrap;margin-bottom:6px}}.id{{color:var(--mut);font-size:13px}}.ks{{font-size:19px;font-family:"Noto Nastaliq Urdu","Geeza Pro",serif}}
label{{display:flex;align-items:center;gap:10px;padding:3px 0}}label b{{width:16px}}audio{{width:240px;height:34px}}label:has(input:checked) b{{color:var(--acc)}}</style>
<h1>{html.escape(a.title)}</h1><p>{len(sec)} items, {len(systems)} versions each in shuffled order. Pick the more natural one or "same". Reply like "id A, id =, ...".</p>{"".join(sec)}''')
print(f"{len(sec)} items -> {a.out}/index.html (key: {a.out}/key.json)")

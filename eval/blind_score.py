"""Score blind picks: python -I eval/blind_score.py out/blind picks.tsv"""
import collections, json, sys
key = json.load(open(f"{sys.argv[1]}/key.json"))
wins = collections.Counter(); n = 0
for line in open(sys.argv[2], encoding="utf-8"):
    if "\t" in line:
        u, L = line.strip().split("\t"); wins[key[u][L]] += 1; n += 1
for s, w in wins.most_common():
    print(f"{s:<14}{w:>4} / {n}  ({100*w/n:.0f}%)")

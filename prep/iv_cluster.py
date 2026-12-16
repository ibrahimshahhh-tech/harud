"""Pass 2: cluster the IndicVoices-R embeddings into speakers and rank them.

Agglomerative (average linkage, cosine) on a 5,000-clip sample to find the natural number of speakers at a
distance threshold, then every clip is assigned to its nearest cluster centroid. A clip is "clean" when its
SNR estimate is above --min-snr and it is within --max-dist of its centroid (so mixed/odd clips are dropped).
usage: python -I prep/iv_cluster.py data/iv_embeds.npz data/iv_speakers.json [--threshold 0.35] [--min-snr 35] [--max-dist 0.25]
"""
import argparse, json
import numpy as np
from sklearn.cluster import AgglomerativeClustering

ap = argparse.ArgumentParser()
ap.add_argument("npz"); ap.add_argument("out")
ap.add_argument("--threshold", type=float, default=0.35, help="cosine distance to merge clusters (Resemblyzer: same speaker ~<0.3)")
ap.add_argument("--min-snr", type=float, default=35.0); ap.add_argument("--max-dist", type=float, default=0.25)
ap.add_argument("--sample", type=int, default=5000)
a = ap.parse_args()

d = np.load(a.npz); E = d["emb"]; E = E / np.linalg.norm(E, axis=1, keepdims=True)
rng = np.random.default_rng(0); idx = rng.choice(len(E), min(a.sample, len(E)), replace=False)
cl = AgglomerativeClustering(n_clusters=None, distance_threshold=a.threshold, metric="cosine", linkage="average").fit(E[idx])
labels_s = cl.labels_; k = labels_s.max() + 1
cent = np.stack([E[idx][labels_s == c].mean(0) for c in range(k)]); cent /= np.linalg.norm(cent, axis=1, keepdims=True)
sims = E @ cent.T; lab = sims.argmax(1); dist = 1 - sims.max(1)
print(f"{k} clusters from {len(idx)} sampled clips at threshold {a.threshold}; assignment dist median {np.median(dist):.3f}")

spk = []
for c in range(k):
    m = lab == c; clean = m & (d["snr"] >= a.min_snr) & (dist <= a.max_dist)
    spk.append({"id": int(c), "clips": int(m.sum()), "minutes": float(d["dur"][m].sum() / 60),
                "clean_clips": int(clean.sum()), "clean_minutes": float(d["dur"][clean].sum() / 60),
                "snr_median": float(np.median(d["snr"][m])) if m.any() else 0.0,
                "paths_clean": [str(p) for p in d["path"][clean]]})
spk.sort(key=lambda s: -s["clean_minutes"])
tot_clean = sum(s["clean_minutes"] for s in spk)
print(f"{'rank':>4} {'clips':>6} {'min':>7} {'clean_min':>9} {'snr':>6}")
for i, s in enumerate(spk[:25]):
    print(f"{i:>4} {s['clips']:>6} {s['minutes']:>7.1f} {s['clean_minutes']:>9.1f} {s['snr_median']:>6.1f}")
print(f"... {len(spk)} speakers; clean total {tot_clean/60:.1f} h of {d['dur'].sum()/3600:.1f} h; "
      f"speakers with >= 20 clean min: {sum(s['clean_minutes'] >= 20 for s in spk)}")
json.dump({"threshold": a.threshold, "min_snr": a.min_snr, "max_dist": a.max_dist, "speakers": spk}, open(a.out, "w"), ensure_ascii=False)

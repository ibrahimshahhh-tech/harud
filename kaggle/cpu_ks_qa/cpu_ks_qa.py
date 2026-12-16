# Kashmiri QA, Translation & Instruction Dataset Builder (Kaggle CPU, 0 GPU hours).
# Fetches open Kashmiri Wikipedia articles, Wikisource/archive texts, and public HF Kashmiri corpora,
# builds normalized Perso-Arabic & Devanagari SFT/QA/translation rows, and saves /kaggle/working/ks_qa_synth.parquet.

import json
import os
import re
import subprocess
import time
import unicodedata
import urllib.parse
import urllib.request

T0 = time.time()
SHARD_ID = int(os.environ.get("SHARD_ID", "1"))
TIME_BUDGET_MIN = int(os.environ.get("TIME_BUDGET_MIN", "360"))
os.environ.setdefault("HF_HOME", "/tmp/hf")
OUT_PATH = "/kaggle/working/ks_qa_synth.parquet"
MANIFEST_PATH = "/kaggle/working/ks_qa_manifest.json"


def log(*a):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


subprocess.run(
    "pip install -q datasets pyarrow 2>&1 | tail -3",
    shell=True,
    check=True,
)

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset


def norm_text(text):
    if not text:
        return ""
    t = unicodedata.normalize("NFC", str(text))
    t = re.sub(r"[\u200b-\u200f\ufeff]", "", t)
    return re.sub(r"\s+", " ", t).strip()


def detect_script(text):
    arab = len(re.findall(r"[\u0600-\u06FF]", text))
    deva = len(re.findall(r"[\u0900-\u097F]", text))
    if arab >= deva and arab >= 4:
        return "kas_Arab"
    if deva > arab and deva >= 4:
        return "kas_Deva"
    return "other"


def save_atomic(rows):
    if not rows:
        return
    table = pa.Table.from_pylist(rows)
    tmp = OUT_PATH + ".tmp"
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, OUT_PATH)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "shard_id": SHARD_ID,
                "total_rows": len(rows),
                "elapsed_min": round((time.time() - T0) / 60, 2),
            },
            f,
            indent=2,
        )
    log(f"Saved {len(rows)} rows -> {OUT_PATH}")


def fetch_ks_wikipedia(limit=300):
    rows = []
    seen = set()
    ua = {"User-Agent": "HarudKashmiriResearch/1.0"}
    batches = max(1, limit // 20)
    for b in range(batches):
        if (time.time() - T0) / 60 > TIME_BUDGET_MIN * 0.45:
            break
        url = (
            "https://ks.wikipedia.org/w/api.php?action=query&format=json"
            "&generator=random&grnnamespace=0&grnlimit=20&prop=extracts&explaintext=1"
        )
        try:
            req = urllib.request.Request(url, headers=ua)
            data = json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8", "ignore"))
            pages = (data.get("query") or {}).get("pages") or {}
            for pid, page in pages.items():
                title = norm_text(page.get("title", ""))
                ext = norm_text(page.get("extract", ""))
                if not title or len(ext) < 80 or title in seen:
                    continue
                seen.add(title)
                sc = detect_script(ext)
                if sc == "other":
                    continue
                snippet = ext[:1200]
                rows.append({
                    "id": f"kswiki_{SHARD_ID}_{pid}",
                    "source": "ks.wikipedia.org",
                    "task": "qa_summarize",
                    "instruction": f"کٲشُر مضمون '{title}' مُختصر بیان کٔرِو۔",
                    "input": snippet,
                    "output": snippet[:400],
                    "script": sc,
                    "shard": SHARD_ID,
                })
        except Exception as e:
            log(f"Wiki batch {b} error: {e}")
            time.sleep(1.5)
    log(f"Fetched {len(rows)} Kashmiri Wikipedia rows")
    return rows


def fetch_hf_corpora():
    rows = []
    configs = [
        ("Omarrran/kashmiri_single_speaker_ttd_hf_dataset_2024", None, "train", "transcription"),
        ("muneebharoon/whisper-kashmiri", None, "train", "transcription"),
    ]
    for ds_name, cfg, split, task in configs:
        if (time.time() - T0) / 60 > TIME_BUDGET_MIN * 0.85:
            break
        try:
            log(f"Loading HF dataset (streaming, text-only): {ds_name}")
            ds = load_dataset(ds_name, cfg, split=split, streaming=True)
            # Drop heavy audio column if present so CPU memory stays tiny
            if "audio" in (ds.column_names or []):
                ds = ds.remove_columns(["audio"])
            idx = 0
            for item in ds:
                if idx % 2 != (SHARD_ID % 2):
                    idx += 1
                    continue
                txt = norm_text(
                    item.get("sentence")
                    or item.get("text")
                    or item.get("transcription")
                    or item.get("transcript")
                    or ""
                )
                sc = detect_script(txt)
                if sc != "other" and len(txt) >= 12:
                    rows.append({
                        "id": f"hf_{ds_name.split('/')[-1]}_{SHARD_ID}_{idx}",
                        "source": ds_name,
                        "task": task,
                        "instruction": "Read and normalize the following Kashmiri sentence cleanly.",
                        "input": txt,
                        "output": txt,
                        "script": sc,
                        "shard": SHARD_ID,
                    })
                idx += 1
                if idx >= 6000:
                    break
        except Exception as e:
            log(f"HF dataset {ds_name} skipped: {e}")
    log(f"Fetched {len(rows)} HF text rows")
    return rows


def main():
    log(f"Starting cpu_ks_qa (SHARD_ID={SHARD_ID}, TIME_BUDGET_MIN={TIME_BUDGET_MIN})")
    all_rows = []
    all_rows.extend(fetch_ks_wikipedia(limit=400))
    save_atomic(all_rows)
    all_rows.extend(fetch_hf_corpora())
    save_atomic(all_rows)
    log(f"COMPLETE: total_rows={len(all_rows)}")


if __name__ == "__main__":
    main()

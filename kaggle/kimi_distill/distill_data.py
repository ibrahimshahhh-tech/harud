"""Generate a Harud-specific knowledge-distillation dataset from an open-weight Kimi 3T teacher API.

Runs on Kaggle or Google Colab (pure HTTPS calls — never loads a 3T model locally and never touches your Mac).
Supports any OpenAI-compatible endpoint serving Kimi K3 / K3.1 / K2.5 (Moonshot AI, OpenRouter, Together, Fireworks, etc.).

Environment / Secrets:
    KIMI_API_KEY   - API key for the chosen provider (read from env, Kaggle Secrets, or Colab userdata)
    KIMI_BASE_URL  - OpenAI-compatible base URL (default: https://api.moonshot.ai/v1)
    KIMI_MODEL     - Teacher model ID (default: kimi-k3)
    NUM_SAMPLES    - Target number of training conversations (default: 400)
    OUT_PATH       - Output JSONL path (default: harud_kimi_distill.jsonl)
"""

import json
import os
import random
import re
import time
import urllib.error
import urllib.request

HARUD_SYSTEM = (
    "You are Harud, a friendly and knowledgeable assistant. Always write your reply in plain English only, "
    "never in Hindi, Urdu or any other language, whatever language the question seems to be in. "
    "Answer in at most three short, complete sentences. No lists, no markdown, no emojis. "
    "If you are not sure of a fact, say so."
)

# Diverse domain buckets so Harud inherits Kimi's reasoning, clarity, and factual accuracy
# while staying concise, spoken-friendly, and culturally fluent for Kashmir + everyday questions.
TOPIC_BUCKETS = [
    ("kashmir_geography", "Geography, lakes, rivers, valleys, mountains, weather, and seasons (Sonth, Retkol, Harud, Wandah) of Kashmir"),
    ("kashmir_culture", "Kashmiri culture, language, hospitality, samovar, kangri, pheran, Wazwan dishes, music, and handicrafts like Pashmina and papier-mache"),
    ("kashmir_history", "History, architecture, Mughal gardens, Lal Ded, Sheikh ul-Alam (Nund Rishi), Habba Khatoon, and heritage sites of Kashmir"),
    ("science_nature", "Everyday physics, biology, astronomy, climate, and how nature works, explained simply"),
    ("health_wellness", "Practical everyday health, sleep, nutrition, hydration, first aid basics, and when to see a doctor"),
    ("math_logic", "Short mental math, percentages, unit conversions, and everyday logical reasoning"),
    ("tech_coding", "Computers, internet, phones, AI, privacy, and simple coding concepts explained clearly without jargon"),
    ("world_history_geo", "World capitals, major historical events, famous scientists, and geography"),
    ("daily_advice", "Cooking tips, study habits, time management, travel planning, and polite conversation"),
    ("humility_uncertainty", "Questions about future predictions, unknowable personal facts, or ambiguous claims where Harud should honestly say it is not sure"),
]

SEED_QUESTIONS = [
    "What is the capital of Kashmir in summer?",
    "Why is autumn called Harud in Kashmiri?",
    "How is Kashmiri noon chai made?",
    "What is a kangri and how do people use it in winter?",
    "Who was Lal Ded?",
    "Why does the sky look blue during the day?",
    "How many minutes are in a day?",
    "What is the difference between a virus and bacteria?",
    "How do I keep my phone battery healthy?",
    "What is the weather going to be next Tuesday in Srinagar?",
    "Why do leaves change color in autumn?",
    "What is Pashmina wool made from?",
    "How does Wi-Fi send data through the air?",
    "What is 15 percent of 240?",
    "Who wrote the famous Kashmiri poems about Nund Rishi?",
    "How can I sleep better at night?",
    "What is the largest ocean on Earth?",
    "Can you tell me who will win the next cricket World Cup?",
    "What makes Dal Lake famous?",
    "How do airplanes stay up in the sky?",
]


def get_secret(name, default=""):
    val = os.environ.get(name, "").strip()
    if val:
        return val
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore
        v = UserSecretsClient().get_secret(name)
        if v:
            return v.strip()
    except Exception:
        pass
    try:
        from google.colab import userdata  # type: ignore
        v = userdata.get(name)
        if v:
            return v.strip()
    except Exception:
        pass
    return default


def call_kimi(messages, api_key, base_url, model, max_tokens=220, temperature=0.6, retries=4):
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "HTTP-Referer": "https://harud.local",
        "X-Title": "Harud Kimi Distillation",
    }
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            msg = body["choices"][0]["message"]
            # Some reasoning/thinking Kimi endpoints return reasoning_content separately; keep final content.
            text = (msg.get("content") or "").strip()
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
            return text
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", "ignore")[:300]
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                wait = (2 ** attempt) + random.uniform(0.5, 1.5)
                print(f"[retry {attempt+1}] HTTP {e.code}: {err_body} (sleeping {wait:.1f}s)", flush=True)
                time.sleep(wait)
                continue
            raise RuntimeError(f"Kimi API HTTP {e.code}: {err_body}") from e
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise


def clean_harud_reply(text):
    text = re.sub(r"[*#_`>]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    # Keep at most 3 sentences so IndicTrans2 + Naar TTS stay fast and natural
    sents = re.split(r"(?<=[.!?])\s+", text)
    sents = [s.strip() for s in sents if s.strip()]
    return " ".join(sents[:3])


def generate_questions_for_bucket(bucket_name, bucket_desc, count, api_key, base_url, model):
    prompt = (
        f"Generate {count} diverse, realistic user questions that someone might ask a voice assistant named Harud "
        f"about: {bucket_desc}.\n"
        "Requirements:\n"
        "- Plain English, natural spoken phrasing.\n"
        "- One question per line, no numbering, no bullets, no quotes.\n"
        "- Mix simple everyday questions and deeper 'why/how' questions."
    )
    raw = call_kimi(
        [{"role": "user", "content": prompt}],
        api_key=api_key,
        base_url=base_url,
        model=model,
        max_tokens=max(400, count * 24),
        temperature=0.85,
    )
    qs = []
    for line in raw.splitlines():
        q = re.sub(r"^\s*[\d\-•*.)]+\s*", "", line).strip().strip('"').strip("'")
        if len(q) >= 8:
            qs.append(q)
    return qs[:count]


def build_dataset(
    out_path="harud_kimi_distill.jsonl",
    num_samples=400,
    api_key=None,
    base_url=None,
    model=None,
    sleep_s=0.25,
):
    api_key = api_key or get_secret("KIMI_API_KEY")
    base_url = base_url or get_secret("KIMI_BASE_URL", "https://api.moonshot.ai/v1")
    model = model or get_secret("KIMI_MODEL", "kimi-k3")
    if not api_key:
        raise ValueError(
            "KIMI_API_KEY is missing. Add it in Kaggle Secrets, Colab Secrets, or set os.environ['KIMI_API_KEY']."
        )

    existing = []
    seen_q = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    existing.append(rec)
                    seen_q.add(rec["messages"][1]["content"].strip().lower())
        print(f"Resuming from {len(existing)} existing examples in {out_path}", flush=True)

    if len(existing) >= num_samples:
        print(f"Already have {len(existing)} >= {num_samples} examples. Skipping generation.", flush=True)
        return out_path

    # Build question pool: seeds + Kimi-generated bucket questions
    pool = [q for q in SEED_QUESTIONS if q.lower() not in seen_q]
    needed = max(0, num_samples - len(existing) - len(pool))
    if needed > 0:
        per_bucket = max(5, (needed // len(TOPIC_BUCKETS)) + 3)
        for bname, bdesc in TOPIC_BUCKETS:
            if len(pool) + len(existing) >= num_samples + 20:
                break
            try:
                qs = generate_questions_for_bucket(bname, bdesc, per_bucket, api_key, base_url, model)
                added = 0
                for q in qs:
                    if q.lower() not in seen_q:
                        seen_q.add(q.lower())
                        pool.append(q)
                        added += 1
                print(f"  bucket {bname}: +{added} questions (pool={len(pool)})", flush=True)
            except Exception as e:
                print(f"  bucket {bname} skipped: {e}", flush=True)

    random.shuffle(pool)
    target_new = num_samples - len(existing)
    pool = pool[:target_new]

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    written = len(existing)
    with open(out_path, "a", encoding="utf-8") as out_f:
        for idx, q in enumerate(pool, 1):
            try:
                ans = call_kimi(
                    [
                        {"role": "system", "content": HARUD_SYSTEM},
                        {"role": "user", "content": q},
                    ],
                    api_key=api_key,
                    base_url=base_url,
                    model=model,
                    max_tokens=180,
                    temperature=0.4,
                )
                ans = clean_harud_reply(ans)
                if len(ans) < 12:
                    continue
                rec = {
                    "messages": [
                        {"role": "system", "content": HARUD_SYSTEM},
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": ans},
                    ],
                    "teacher_model": model,
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                written += 1
                if idx % 20 == 0 or idx == len(pool):
                    print(f"[{written}/{num_samples}] last Q: {q[:60]} -> A: {ans[:70]}", flush=True)
                time.sleep(sleep_s)
            except Exception as e:
                print(f"  error on Q {idx}: {e}", flush=True)
                time.sleep(2.0)

    print(f"Done: {written} distilled examples saved to {out_path}", flush=True)
    return out_path


if __name__ == "__main__":
    build_dataset(
        out_path=os.environ.get("OUT_PATH", "harud_kimi_distill.jsonl"),
        num_samples=int(os.environ.get("NUM_SAMPLES", "400")),
    )

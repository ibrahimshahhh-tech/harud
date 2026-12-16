# Harud (ہَرُد) — Open Kashmiri Neural Speech & AI

**Harud** (*Autumn in Kashmir*) is an open-source neural text-to-speech (TTS) and AI project for **Kashmiri (کٲشُر)** — featuring a fine-tuned `svara-tts-v1` GGUF speech model decoded with **24 kHz SNAC** via `llama.cpp` (runs natively on Apple Silicon Metal or CPU), **63+ Valley voices**, expressive emotions, a **Kashlish-to-Kashmiri** transliterator, a web studio, and the **Harud Brain** conversational backend.

- **Live Showcase & Voice Explorer:** [ibrahimshahhh-tech.github.io/harud](https://ibrahimshahhh-tech.github.io/harud/)
- **Pretrained Model Weights (Free Download):** [Harud v12 GGUF (`kashmiri-svara-v12.Q4_K_M.gguf`, 1.9 GB)](https://github.com/ibrahimshahhh-tech/harud/releases/tag/v12)

---

## Highlights

- **Natural 24 kHz Kashmiri Speech:** Fine-tuned `svara-tts-v1` quantized to GGUF (`Q4_K_M`) for fast local inference on an 8 GB Mac (`llama.cpp` Metal) or Linux/Windows CPU/GPU, paired with the `hubertsiuzdak/snac_24khz` neural audio codec.
- **63+ Kashmiri Voices & Emotions:** Studio male & female voices plus 61+ regional Kashmiri speakers across districts, with optional emotion tags (`happy`, `sad`, `anger`, `fear`, `surprise`, `disgust`).
- **Harud v12 Model:** Refined studio speech + 63+ voices + 11 Kashmiri song collections (see [`models.tsv`](models.tsv)).
- **Web Studio & Kashlish Input:** Interactive web UI (`site/public/`) with built-in Romanized Kashlish → Perso-Arabic Kashmiri transliteration (`site/public/lib/kashlish.js`) and local API server (`site/server.py`).
- **Training & Evaluation Pipeline:** Reproducible Kaggle/Colab fine-tuning notebooks, data preparation utilities (`prep/`), evaluation scripts (`eval/`), and the Kaggle-hosted `harud_brain` conversational service (`kaggle/harud_brain/`).

---

## Quickstart (Run Harud Locally)

### 1. Clone & install dependencies

```bash
git clone https://github.com/ibrahimshahhh-tech/harud.git
cd harud
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Apple Silicon (M1/M2/M3/M4):** Install `llama-cpp-python` with Metal acceleration enabled:
> ```bash
> CMAKE_ARGS="-DGGML_METAL=on" pip install --force-reinstall --no-cache-dir llama-cpp-python
> ```

### 2. Download the Harud v12 GGUF model (free from GitHub Releases)

```bash
./download_model.sh
```

This fetches the split `v12` release assets (`part-aa`, `part-ab`, `part-ac`), reassembles `models/kashmiri-svara-v12.Q4_K_M.gguf` (1.95 GiB), and verifies its SHA-256 checksum automatically.

### 3. Synthesize Kashmiri speech from the CLI

```bash
./harud "کٲشُر زبان چھِ سٲنؠ پہچان۔" -o hello.wav --play
```

Optional flags:

```bash
./harud "تُہؠ چھِوُا وارَے؟" --voice female --emotion happy -o greeting.wav
./harud "کٲشُر متن" --model v12 --temp 0.6 -o out.wav
```

### 4. Launch the Local Web Studio

```bash
.venv/bin/python -I site/server.py
```

Then open **http://localhost:8642** in your browser.

---

## Repository Structure

| Path | Description |
| --- | --- |
| `harud` | Zsh CLI wrapper for local Kashmiri TTS synthesis (`llama.cpp` + SNAC) |
| `yemberzal_say.py` | Core GGUF inference + 24 kHz SNAC decoding engine with loanword handling |
| `models.tsv` | Model registry (`v12`, `naar`, `kong`, `boin`, `sheen`, `wular`, `sonth`) |
| `harud-cli` | Lightweight CLI client for the Kaggle-hosted Harud Brain |
| `site/` | Local API server (`server.py`, `harud_engine.py`), Cloudflare Pages Functions (`functions/`), and static Web Studio (`public/`) |
| `prep/` | Data preprocessing, Kashlish transliteration, and loanword normalization |
| `eval/` | Speech evaluation scripts and benchmarks |
| `kaggle/` | Fine-tuning scripts (`svara_ft*`), `harud_brain`, distillation (`kimi_distill`), and Colab/Kaggle notebooks |

---

## Hosting & Cost

Everything in this repository is hosted **100% free on GitHub**:
- **Source code & notebooks:** Public GitHub repository
- **Live web showcase & 63+ voice samples:** GitHub Pages (auto-deployed from `site/public/`)
- **Harud v12 GGUF weights (1.9 GB):** GitHub Releases (`v12`)

---

## License

Released under the [MIT License](LICENSE).

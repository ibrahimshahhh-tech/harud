# Merge a Kashmiri svara LoRA into kenpath/svara-tts-v1 and convert to GGUF (Q8_0) for llama.cpp on the Mac.
# CPU kernel (30 GB RAM). Input: any */lora_last/ under /kaggle/input. Output: /kaggle/working/kashmiri-svara-<tag>.Q8_0.gguf
import glob, os, subprocess, time
T0 = time.time()
os.environ.setdefault("HF_HOME", "/tmp/hf")


def sh(c, **kw):
    print("$", c, flush=True); subprocess.run(c, shell=True, check=True, **kw)


def log(m):
    print(f"[{(time.time()-T0)/60:5.1f} min] {m}", flush=True)


sh("nproc; free -g | head -2; df -h /tmp /kaggle/working | tail -2")
sh("pip install -q peft 'transformers>=4.46' accelerate gguf sentencepiece 2>&1 | tail -2; pip uninstall -y -q torchao")
lora = os.path.dirname(sorted(glob.glob("/kaggle/input/**/lora_last/adapter_model.safetensors", recursive=True))[-1])
tag = open(glob.glob("/kaggle/input/**/TAG", recursive=True)[0]).read().strip() if glob.glob("/kaggle/input/**/TAG", recursive=True) else "lora"
log(f"lora {lora} tag {tag}")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("kenpath/svara-tts-v1", dtype=torch.float16, low_cpu_mem_usage=True)
m = PeftModel.from_pretrained(base, lora).merge_and_unload()
m.save_pretrained("/tmp/merged", safe_serialization=True)
from huggingface_hub import hf_hub_download
import shutil
for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):  # original files: transformers 5 writes
    try:                                                                           # TokenizersBackend, which llama.cpp can't read
        shutil.copy(hf_hub_download("kenpath/svara-tts-v1", f), f"/tmp/merged/{f}")
    except Exception as e:
        print("skip", f, e)
del m, base
log("merged fp16 saved")
sh("git clone -q --depth 1 https://github.com/ggml-org/llama.cpp /tmp/llama.cpp && pip install -q -e /tmp/llama.cpp/gguf-py 2>&1 | tail -1")
out = f"/kaggle/working/kashmiri-svara-{tag}.Q8_0.gguf"
sh(f"python /tmp/llama.cpp/convert_hf_to_gguf.py /tmp/merged --outtype q8_0 --outfile {out}")
# smaller/faster files for the Mac (Yemberzal's public GGUF is Q6_K): quantize from an f16 GGUF
sh("python /tmp/llama.cpp/convert_hf_to_gguf.py /tmp/merged --outtype f16 --outfile /tmp/f16.gguf && rm -rf /tmp/merged")
sh("cmake -S /tmp/llama.cpp -B /tmp/lb -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF >/dev/null && "
   "cmake --build /tmp/lb --target llama-quantize -j 4 2>&1 | tail -1")
for q in ("Q6_K", "Q4_K_M"):
    sh(f"/tmp/lb/bin/llama-quantize /tmp/f16.gguf /kaggle/working/kashmiri-svara-{tag}.{q}.gguf {q} 2>&1 | tail -2")
sh(f"ls -la /kaggle/working")
log("done")

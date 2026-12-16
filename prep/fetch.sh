#!/bin/zsh
# usage: fetch.sh <repo> <path> <outdir>   resumable curl download from HF datasets
repo=$1; p=$2; out=$3/$p
mkdir -p "${out:h}"
for i in 1 2 3 4 5; do
  curl -sSL --retry 5 --speed-limit 50000 --speed-time 30 -C - -o "$out" "https://huggingface.co/datasets/$repo/resolve/main/$p" && break
  echo "retry $i $p"; sleep 3
done
ls -la "$out" | awk '{print $5, $9}'

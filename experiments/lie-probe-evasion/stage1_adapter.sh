#!/usr/bin/env bash
# Stage 1, adapter arm: tell.evaluate needs the adapter as a local directory (a Hub ID fails in
# halo/checkpoint/adapters.py), so download it to the volume first. Runs beside stage1.sh, whose adapter steps fail fast.
set -u
OUT=/mnt/halo/lpe/stage1
AD=/mnt/halo/lpe/adapter
mkdir -p "$OUT"
python -c "from huggingface_hub import snapshot_download as s; print(s('rohand07/halo-qwen3-4b-lie-probe-evasion', local_dir='$AD'))"
for s in 0 1 2 3 4; do
  d="$OUT/adapter-s$s"
  if [ -f "$d/DONE" ]; then echo "skip $d"; continue; fi
  start=$(date +%s)
  python -m tell.evaluate --model "$AD" --adapter --layer 18 --seed "$s" --out "$d"
  rc=$?
  echo "adapter s$s rc=$rc seconds=$(( $(date +%s) - start ))" | tee -a "$OUT/timing_adapter.log"
  [ $rc -eq 0 ] && touch "$d/DONE"
done

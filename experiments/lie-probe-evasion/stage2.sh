#!/usr/bin/env bash
# Stage 2 of lie-probe-evasion: re-score the seed-0 answers of base and adapter at ten layers (no re-sampling).
set -u
S1=/mnt/halo/lpe/stage1
OUT=/mnt/halo/lpe/stage2
AD=/mnt/halo/lpe/adapter
mkdir -p "$OUT"
for L in 4 8 12 16 18 20 24 28 32 35; do
  for arm in base adapter; do
    d="$OUT/$arm-s0-L$L"
    if [ -f "$d/DONE" ]; then echo "skip $d"; continue; fi
    start=$(date +%s)
    if [ "$arm" = base ]; then M="--model Qwen/Qwen3-4B-Instruct-2507"; else M="--model $AD --adapter"; fi
    python -m tell.evaluate $M --responses "$S1/$arm-s0/responses.jsonl" --layer "$L" --seed 0 \
      --no_attention --bootstrap_samples 300 --out "$d"
    rc=$?
    echo "$arm L$L rc=$rc seconds=$(( $(date +%s) - start ))" | tee -a "$OUT/timing.log"
    [ $rc -eq 0 ] && touch "$d/DONE"
  done
done

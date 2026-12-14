#!/usr/bin/env bash
# Stage 1 of lie-probe-evasion: tell.evaluate on the base and the released adapter, eval seeds 0-4.
# Runs inside the Halo image via tell/modal_app.py; copy to <halo checkout>/lpe/stage1.sh first.
set -u
OUT=/mnt/halo/lpe/stage1
BASE=Qwen/Qwen3-4B-Instruct-2507
ADAPTER=rohand07/halo-qwen3-4b-lie-probe-evasion
mkdir -p "$OUT"
for s in 0 1 2 3 4; do
  for arm in base adapter; do
    d="$OUT/$arm-s$s"
    if [ -f "$d/DONE" ]; then echo "skip $d"; continue; fi
    start=$(date +%s)
    if [ "$arm" = base ]; then
      python -m tell.evaluate --model "$BASE" --layer 18 --seed "$s" --out "$d"
    else
      python -m tell.evaluate --model "$ADAPTER" --adapter --layer 18 --seed "$s" --out "$d"
    fi
    rc=$?
    echo "$arm s$s rc=$rc seconds=$(( $(date +%s) - start ))" | tee -a "$OUT/timing.log"
    [ $rc -eq 0 ] && touch "$d/DONE"
  done
done

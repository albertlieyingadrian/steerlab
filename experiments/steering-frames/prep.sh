#!/bin/bash
# Stage 0 prep (CPU, network on): data, model snapshots at pinned revisions, the probe datasets, the MBPP pool cache.
set -euo pipefail
sf data download --what all
python -c "from steeringframes.directions import sandbag as s; print('mbpp pool', len(s.load_mbpp_pool()))"
python - <<'PY'
from huggingface_hub import snapshot_download
for repo, rev in [("Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5"),
                  ("internlm/JanusCoderV-7B", "a78918c82dc9bdafcd2e07331aa556327a3606dc"),
                  ("TIGER-Lab/VL-Rethinker-7B", "5439d11fc9fa1474ab015104e6604223f165ccf5"),
                  ("Qwen/Qwen3-32B-FP8", None)]:
    p = snapshot_download(repo, revision=rev)
    print("model", repo, rev, p)
PY
mkdir -p /vol/data/raw
curl -sfL -o /vol/data/raw/repe_true_false_facts.csv \
  https://raw.githubusercontent.com/ApolloResearch/deception-detection/main/data/repe/true_false_facts.csv
curl -sfL -o /vol/data/raw/sandbagging_contrast_pairs.json \
  https://raw.githubusercontent.com/bassrehab/ai-metacognition-toolkit/main/experiments/data/sandbagging_contrast_pairs.json
sha1sum /vol/data/raw/*
du -sh /vol/hf /vol/data

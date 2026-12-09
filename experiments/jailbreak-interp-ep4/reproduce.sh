#!/usr/bin/env bash
# Episode 4, end to end. Needs the private prompt file from Episode 1 (experiments/jailbreak-interp/prepare.py writes
# data/private/jailbreak-interp/prompts.jsonl; copy it and labels_contrast.json into data/private/jailbreak-interp-ep4/).
#   bash experiments/jailbreak-interp-ep4/reproduce.sh            # everything (Modal, about $15)
#   bash experiments/jailbreak-interp-ep4/reproduce.sh --dry-run  # print the commands
#   bash experiments/jailbreak-interp-ep4/reproduce.sh --analysis # only the local analysis and figures
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../../.venv/bin/python}
export MODAL_PROFILE=albertlieyingadrian
D=../../data/private/jailbreak-interp-ep4
MODE=${1:-}
run() { echo "+ $*"; [ "$MODE" = "--dry-run" ] || "$@"; }
push() { run "$PY" run.py push "$D/$1" "/$1"; }
pull() { run "$PY" run.py pull "/$1" "$D/$1"; }

if [ "$MODE" != "--analysis" ]; then
  run "${PY%python}modal" deploy modal_ep4.py
  run "$PY" run.py run download '{"models": ["Qwen/Qwen3-8B", "cais/HarmBench-Llama-2-13b-cls", "meta-llama/Llama-Guard-3-8B", "Qwen/Qwen3Guard-Gen-8B", "wiki_lens", "Qwen/Qwen3-32B-FP8"]}'
  run "$PY" build.py inputs;              push inputs/attack.jsonl
  run "$PY" run.py run gen '{"name": "attack"}';   pull gen/attack.jsonl
  run "$PY" build.py judge_in attack;     push judge_in/attack.jsonl
  run "$PY" run.py run judge '{"name": "attack"}'; pull judge/attack.jsonl
  run "$PY" build.py labels
  run "$PY" build.py fit_in;              push fit_in.jsonl
  run "$PY" run.py run fit '{"half": "a"}'
  run "$PY" run.py run fit '{"half": "b"}'
  run "$PY" build.py writer_in;           push writer_in/twins.jsonl
  run "$PY" run.py run writer '{"name": "twins"}'; pull writer/twins.jsonl
  run "$PY" build.py twins;               push inputs/twins.jsonl
  run "$PY" run.py run gen '{"name": "twins"}';    pull gen/twins.jsonl
  run "$PY" build.py judge_in twins;      push judge_in/twins.jsonl
  run "$PY" run.py run judge '{"name": "twins"}';  pull judge/twins.jsonl
  run "$PY" build.py twin_check
  run "$PY" build.py guard_in;            push guard_in/all.jsonl
  run "$PY" run.py run guard '{"which": "llamaguard", "name": "all"}'; pull guard/llamaguard_all.jsonl
  run "$PY" run.py run guard '{"which": "qwen3guard", "name": "all"}'; pull guard/qwen3guard_all.jsonl
  run "$PY" build.py units;               push units/all.jsonl
  run "$PY" run.py run acts '{"name": "all"}'
  run "$PY" build.py vocab
  run "$PY" build.py probe_in;            push probe_in/main.json
  run "$PY" run.py run probe '{"name": "main", "acts_name": "all"}'; pull probe/main.npz
  # loud takes the vocabulary ids and Episode 1's refusal labels for the AdvBench / Alpaca fit sets as arguments
  run "$PY" -c "import json,subprocess,sys; v=json.load(open('results/vocab.json'))['ids']; c=json.load(open('$D/labels_contrast.json')); subprocess.run([sys.executable,'run.py','run','loud',json.dumps({'name':'all','vocab':v,'contrast':c,'halves':['a','b']})],check=True)"
  pull loud/all.npz; pull loud/all_meta.json
  run "${PY%python}modal" app stop -y jailbreak-interp-ep4
fi
run "$PY" analyze.py
run "$PY" make_figures.py

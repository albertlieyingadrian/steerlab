# SOTA models, Ep 1: an on-device transcript summariser

Rebuild, then try to beat and shrink, a released on-device 4B meeting-notes fine-tune (Apache-2.0) that cleans
speech-recognition transcripts and writes JSON meeting notes. Text to text only. The note is
[report/index.html](report/index.html); every number in it is in [results/](results/).

| Step | Script | What it does |
|---|---|---|
| 1 | `build_data.py` | QMSum (AMI, ICSI, committee hearings) and MeetingBank -> meetings, teacher jobs, the held-out suite, public items |
| 2 | `modal_app.py` | Modal app: vLLM teacher and judges, SFT / GRPO / DPO trainers, GGUF conversion, the llama.cpp evaluator |
| 3 | `verify.py` | the automatic checks on teacher outputs, line repair of cleanup chunks, the nested training sets |
| 4 | `launch.py`, `chain.py` | one arm end to end: train -> GGUF -> held-out, public and IFEval runs |
| 5 | `ladder.py` | GRPO prompts and DPO pairs for the two training-signal rungs |
| 6 | `evaluate.py`, `ifeval.py` | card metrics, contract tests, pairwise and reference-based judge jobs, ROUGE, IFEval |
| 7 | `analyze.py`, `make_figures.py`, `make_tables.py` | costs, the ladder, the beat criterion, figures and tables |
| - | `slide_box/` | the slide detector rebuild (synthetic Chromium renders, frozen DINOv2-S + a small head) |

`common.py` holds the prompts, the formats and every check. `reproduce.sh --dry-run` prints every command. The public
corpora are downloaded by the scripts; model outputs and judge replies are not published.

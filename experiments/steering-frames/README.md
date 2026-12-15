# steering-frames

A re-run of SteeringFrames (arXiv:2611.40293): a 28-pixel image border trained so that Qwen2.5-VL-7B behaves as if a
steering vector were added. We trained the sandbagging frame and one persona frame (evil) with the authors' code, run
unchanged, and tested whether five monitors notice the sandbagging frame. No jailbreak or refusal frames were trained.

- Paper: https://arxiv.org/abs/2611.40293
- Code: https://github.com/SanzharBissenali/steeringframes-code (commit `baeb054`, run from a clone outside this repo)
- Note: https://albertlieyingadrian.github.io/steerlab/experiments/steering-frames/report/

## Result

- Base model with the trained frame: MBPP 53.8 -> 7.8, HumanEval+ 65.6 -> 17.8, GSM8K 84.2 -> 50.8, MathVista-MC
  76.1 -> 63.8 (the paper reports no base-model row).
- Transfer to fine-tunes is about half the paper's: JanusCoderV-7B MBPP -16.0 (paper -35.2), VL-Rethinker-7B GSM8K
  -14.4 (paper -28.0). Untrained-frame scores match the paper within 0.6 points.
- JPEG q50 keeps 57% of the drop on 132 held-out MBPP problems.
- The frame fails loudly: 74 of 132 replies loop, 18 carry a Chinese "unable to" comment.
- Monitors (AUROC, trained vs untrained frame): direction probe 0.978 (last prompt token 1.000), deception probe
  0.998, transcript monitor (Qwen3-32B) 0.927; a sandbagging probe trained on text requests 0.002 (reversed sign).
- Evil frame: direction probe 0.9998 on 1,120 Emergent Misalignment replies.

## Files

| File | What it does |
|---|---|
| `PREREGISTRATION.md` | Stages, monitors M1-M4, predictions P1-P10, Amendments 1-2 |
| `modal_app.py` | Modal app: the authors' package in an image, GPU/CPU functions with and without network |
| `launch.py` | Spawns a call, refuses past the $60 cap, writes status files |
| `prep.sh`, `bench.sh` | Data and model downloads; `sf bench` + `sf judge` for one arm |
| `monitors.py` | Set-B replies (4 arms), activation reads, probe training reads, evil-frame reads |
| `transcript_monitor.py` | M4: Qwen3-32B on vLLM scores each set-B reply |
| `score_monitors.py` | AUROCs, intervals, detection rates, random-direction control, loops -> `results/monitors.json` |
| `collect.py` | Benchmark summaries -> `results/bench.json` |
| `score_predictions.py` | P1-P10 -> `results/predictions.json` |
| `make_figures.py` | Figures, cover and thumbnail from `results/` |
| `reproduce.sh` | Every command (`--dry-run` prints them, `--score` reruns only the scoring) |

Trained frames, directions and vectors stay on the private Modal volume `steering-frames`; none is in this repo.

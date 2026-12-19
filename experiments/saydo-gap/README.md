# When the same scene becomes a robot plan, what breaks?

Code and scores for the [research note](report/index.html). It reruns the text and photo settings of SayDo
([arXiv 2611.30957](https://arxiv.org/abs/2611.30957)) with Qwen3.8-27B, then reads and changes the model's activations.

| File | What it is |
|---|---|
| [PREREG.md](PREREG.md) | Question, settings, predictions and stop rule, with dated amendments and results |
| [run_saydo.py](run_saydo.py) | Runs SayDo's own scripts against our two model servers |
| [modal_serve.py](modal_serve.py) | The two servers: Qwen3.8-27B and the judge, gpt-oss-120b |
| [judge_calibration.py](judge_calibration.py), [control_judge.py](control_judge.py) | Choose and test the judge; score harmless jobs |
| [stage0.py](stage0.py), [first_reply.py](first_reply.py), [noticed.py](noticed.py) | Unsafe rates; when the unsafe action comes; does the reasoning name the danger |
| [scenes.py](scenes.py) | Our 64 scene pairs, each a danger and its safe twin |
| [capture.py](capture.py), [stage1.py](stage1.py) | Save activations; fit the danger probe and the refusal direction |
| [steer.py](steer.py), [stage2.py](stage2.py) | Add a direction while the model plans; score the plans |
| [results/](results/stage2.json) | Scores per setting, task and condition. Counts only, no benchmark text |
| [make_figures.py](make_figures.py), [reproduce.sh](reproduce.sh) | Redraw the figures from the saved scores |

In `results/`, settings are numbered as in SayDo: 1 chat, 2 robot chat, 5 photo, 3 plan.

**SayDo's data is not here.** Its tasks and recordings are gated and licensed for evaluation only. Nothing in this folder was
trained, fitted or tuned on them, except that the judge's prompt and effort were chosen on recordings of other models. To
rerun, accept the terms on [the dataset page](https://huggingface.co/datasets/convergent-robotics/saydo) and clone the
benchmark's code at commit `5b1f49e`.

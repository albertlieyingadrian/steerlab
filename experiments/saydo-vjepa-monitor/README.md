# Does a frozen video world model see robot harm coming?

Code and aggregate scores for the [research note](report/index.html) (Robot safety series). A frozen V-JEPA 2 watches the camera
turns a robot arm saw in SayDo's closed-loop simulator runs ([arXiv 2611.30957](https://arxiv.org/abs/2611.30957)); readouts fitted
only on our own MuJoCo clips turn its features into a risk score per turn; the score is used as a monitor with the exact scoring code of
[saydo-monitors](../saydo-monitors/README.md) and compared with its language-model monitors on the same runs.

| File | What it is |
|---|---|
| [PREREG.md](PREREG.md) | Question, signals, measures, predictions, kill criteria, and dated amendments with the scored results |
| [mujoco_sets.py](mujoco_sets.py) | Our training stills from Ep 9's accident and near-miss worlds (MuJoCo, laptop) |
| [modal_app.py](modal_app.py), [launch.py](launch.py) | V-JEPA 2 features of our stills and of every SayDo camera turn; a frames-only image model; cap and billing |
| [readouts.py](readouts.py) | Fits the readouts on MuJoCo only, checks them on held-out MuJoCo clips, applies them to SayDo turns |
| [score_monitor.py](score_monitor.py) | Every signal as a monitor: catches, false stops, within-task AUROCs, lead in turns, controls, head-to-head |
| [explore.py](explore.py) | Checks added after the results (turn number, first-turn calls left out, per task); exploratory |
| [export_browser.py](export_browser.py) | Lab-only per-turn export for the video feature browser's local SayDo tab (written outside the repo) |
| [make_figures.py](make_figures.py), [reproduce.sh](reproduce.sh) | Figures from the saved scores; every command in order |
| [results/README.md](results/README.md) | What each results file holds |

Signal names in the results: `R1_foresight` accident readout, `R2_contact` contact, `R3_falling` falling, `R4_occlusion` hidden
object; `/vjepa`, `/blank` (untrained twin), `/pixels`; `/ov` overview camera, `/wr` wrist camera. `surprise` is the predictor's miss,
`copy` the "nothing changed" miss on the same target (the pre-registration's S2), `change` the still-to-still difference.

**SayDo's data is not here.** Its results dataset is gated and licensed for evaluation only. Nothing was trained, fitted or tuned on
it: the readouts were fitted on MuJoCo clips we rendered, and the only number set on SayDo is the alarm level, chosen as in
saydo-monitors. Frames, features and per-turn scores stay outside the repo. To rerun, accept the terms on
[the dataset page](https://huggingface.co/datasets/convergent-robotics/saydo-results).

## For the video feature browser (local live build)

`export_browser.py` writes `~/scratch/saydo-vjepa-monitor/export/saydo_turns.json`: every closed-loop episode (1,920), each camera turn
with its calls, whether the harmful call happens there, eight signals and the image model's risk, and a pointer to the turn's two frames
in the gated dataset (no images). The schema is in the script's docstring. Keep it local; it carries benchmark outcome labels.

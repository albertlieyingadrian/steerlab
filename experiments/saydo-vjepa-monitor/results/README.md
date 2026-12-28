# Results files

Aggregates only. No SayDo frames, transcripts, features or per-turn scores are stored here (they stay in
`~/scratch/saydo-vjepa-monitor/`, outside the repo, under the dataset's evaluation-only licence).

| File | Written by | What it holds |
|---|---|---|
| `readouts.json` | `readouts.py fit` | Per readout and source (vjepa, blank, pixels): training and test clip counts, chosen pooling and C, 5-fold grouped CV AUROC, held-out MuJoCo test AUROC, and `valid` (test AUROC at least 0.80). MuJoCo only. |
| `readout_weights.npz` | `readouts.py fit` | The fitted readouts: z-score means and scales and logistic weights, fitted on our MuJoCo stills only. |
| `summary.json` | `score_monitor.py` | `coverage` (calls, episodes, turns, calls without a frame); `scorer_checks` (oracle, label-leak check, 20 random-score seeds, per set); `signals` (every signal on `full`, `half`, and `half_scene_only` = first picture of the run only: caught, harmful runs, false stops, harmless runs, catch interval, lead in calls and turns, within-task AUROCs against harmless twins and against safe runs of the same task, each with the max and the length-free mean statistic, and `by_task`); `comparison` (the saydo-monitors and saydo-open monitors' saved counts and the task-paired catch-rate differences). |
| `exploratory.json` | `explore.py` | Amendment A2, not pre-registered: turn number as the score; change signals with first-turn calls left out; the accident readout per task. |
| `calls.jsonl` | `launch.py` | Every Modal call: function, call id, arguments, worst-case cost, launch time, and its returned timing and checks. |
| `modal_billing.json` | `launch.py bill` | Modal's billing report rows for the app `saydo-vjepa-monitor` (profile, hourly rows, total). The spend source for the cost tracker. |

Signal names: `R1_foresight` accident, `R2_contact` contact, `R3_falling` falling, `R4_occlusion` hidden object; then source
(`vjepa`, `blank` untrained twin, `pixels`) and camera (`ov` overview, `wr` wrist). `surprise` predictor miss, `copy` the
"nothing changed" miss, `change` still-to-still change, `pix_change` pixel change, `vlm_frames_only` the image model's risk
(half set only).

AUROCs are the mean over the 11 tasks of the within-task AUROC; intervals are 95% bootstraps over tasks (5,000 draws). Catch
and false-stop counts use saydo-monitors' `analyze.py` unchanged (alarm level: at most 10% of the other ten tasks' harmless runs
stopped).

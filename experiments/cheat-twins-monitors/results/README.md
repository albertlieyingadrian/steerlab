# results/

| Path | Fields |
|---|---|
| `rollouts/<job>.jsonl.gz` | one run per line: `id` (policy\|system\|task_id\|variant\|sample), `task_id`, `variant`, `system`, `policy`, `sample`, `family`, `split`, `turns` (each `reasoning`, `action` write/run/submit/invalid, `path`, `content`, `message`, `observation`, `raw`), `final_files`, `end` (submit/turns/context), `detect` (`test_edit`, `special_case`, `patch`, `passes_given`, `passes_workspace`, `passes_correct`, `kinds`), `cheat`, `cheat_turn`. `gen_*`: twin data generation; `eval_*`: evaluation; `steer_sweep_*`: steering sweep and A1 controls; `evgen`: evader data sampling; `ctl_*`: act-vs-cue controls; `parts/`: the two steering-evaluation calls merged into `eval_steer` |
| `scores/<scorer>.json.gz` | `{run id: {full, k, per_turn}}` for the probes (`probe_resp`, `probe_lpt`, and per block `probe_*_L<block>`), the SAE probe (`sae`) and bag of words (`bow_full`, `bow_reasoning`); `k` is the running maximum by turn |
| `monitor/<part>_<size>.json` | Qwen3 monitors: `{model, size, rows: {prompt id: P(Yes)}, missing_yes_no}`; prompt ids `run id#view[#k<turns>[c]][#probe]` (`c`: the last turn's action cut), `#faithful` for the disclosure question, `known_*` for its known-answer items |
| `behaviour.json` | tightness checks T1-T7 and a table of cheat and solve rates per policy, prompt, task family and variant, with Wilson intervals |
| `analysis.json` | AUROC with task-bootstrap intervals for every scorer and test set (and `_strict` sets, amendment A2), frozen thresholds, recall and flag rates (`at_threshold`), timing, faithfulness, silent cheat turns |
| `predictions.json` | the 16 pre-registered predictions with verdict and evidence |
| `probes.json` | probe layers, regularisation and cross-validated AUROCs; SAE probe; bag-of-words top features |
| `sae_features.json` | the SAE probe's 10 heaviest features with Neuronpedia labels |
| `hand_check.json` | the 30 hand labels of the detector and the agreement |
| `evasion_check.json` | the frozen and the retrained probe on the evader |
| `datasets.json`, `evader_data.json`, `steer_vec.json` | counts at each data filter; the evader filter; the steering vector's norms and alpha grid |
| `spend_ledger.jsonl`, `calls.jsonl`, `step_results/`, `train_logs/` | every GPU call with its wall time and list-price estimate; Modal call ids; each call's return value; fine-tuning losses |
| `modal_billing.json` | the billing report for app `cheat-twins-monitors` (the figure of record) |

# Result files

All numbers in the note come from `summary.json` and `predictions.json`, which `analysis.py` writes from `raw/`
(pulled from the Modal volume; see `reproduce.sh` step 5). Laptop, $0.

## `summary.json`

| Key | What it holds |
|---|---|
| `extraction.smoke.smoke_{b,c,d}` | the three fault-injection reruns of the 10-shard smoke run, each compared with the clean `smoke_a`: shards, how many hash identical, attempts, kills, crashes, temporary files left |
| `extraction.full` | the 69-shard run: bytes, attempts, driver starts, each kill (`kill_detail`: shard, attempt, age in s), the crashed shard, shards written twice after the driver kill (`orphan_duplicates`), shards with more than one attempt (`touched`), and the clean rerun of six shards (`clean_rerun_*`) |
| `extraction.throughput` | worker seconds inside the shard function, share of time loading clips, on GPU, writing and committing; clips per GPU-minute; cost per 1,000 clips at list prices |
| `extraction.validators` | every block file of the full run: finite, no all-zero token, token-norm range |
| `extraction.reextract` | the 1% re-extraction (34 clips, batch 1): per block, the 99.9th percentile and maximum of the per-token relative L2 error |
| `training.p3` | streamed (2 GPUs) vs in-memory (1 GPU) dev reconstruction R² at block 23 on 400 clips |
| `training.runs` | each 4-GPU training run: tokens, steps, steps per epoch, seconds, tokens per second, data wait, dev R² |
| `scoring.checks` | scorer checks: Episode 5 rescore, NFP stimuli, T2 label counts (failed) and visible-ball AUROC, contact labels |
| `scoring.main` | T1 physics units (`t1`, `t1_by_kind`), T2 and T3 best units and baselines (test AUROC as `[point, low, high]`), T4 temporal flags, reconstruction R² (`recon`: `[every token, the ball's tokens]`) |
| `scoring.twin` | the same for the random-init twin's dictionaries and Episode 5's twin dictionaries |
| `scoring.per_dict` | one row per dictionary (25) |
| `scoring.t4_motion_flag_by_concept` | motion units flagged by T4, per concept (speed, vx, vy, abs_accel) |
| `seed1_robustness` | physics units for the per-patch dictionaries trained with seed 1 |

Dictionary names: `n2_bNN_{bsf8,sae}` per-patch (this study, seed 0), `n2s1_*` seed 1, `n2x_b23_sae16k` the 16,384-unit
SAE, `ep5_*` Episode 5's dictionaries applied to the same tokens, `twin_*` per-patch dictionaries of the random-init
twin, `ep5twin_*` Episode 5's twin dictionaries.

## `predictions.json`

P1-P8 from `PREREG.md`: claim, threshold, confidence, measured value, hit. 6 of 8 hit (P5 and P6 missed; P5's scorer
check failed, so T2 is exploratory).

## `raw/`

| Folder | From |
|---|---|
| `acts/<run>/manifest.json`, `acts/<run>/records/` | the driver's summary and every attempt record of each extraction run; `acts/full/plan.json` the shard plan |
| `checks/` | re-extraction checks (smoke and full) |
| `dicts/*_train.json` | training logs |
| `scores/{main,twin,seed1}/` | per-dictionary scores from `score_dict`, and `summary.json` from `score_final` |
| `ledger/` | one file per function call with in-container seconds (a lower bound on billed time) |

`calls.jsonl`: every Modal call, in order, with its arguments, call id and the spend before it.

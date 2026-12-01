# Filtering vs RL against a detector (Model voice, Episode 11)

The note: [report/index.html](report/index.html). Episode 5, RL against our 9B detector: [../detector-evasion/](../detector-evasion/).

A public tweet-writer LoRA for Inkling-2-Mini was trained with rejection sampling (ReST): drafts were kept only when a
three-model human-vs-AI ensemble scored them human, then fine-tuned on. Its card reports it "more human than Opus 5.5"
by that same ensemble. This study rebuilds the pipeline on its released data (MIT), adds an RL arm against the same
ensemble at a matched number of detector queries, swaps in a detector we trained ourselves as the reward, and scores
every arm on 71 held-out sparks with detectors no arm trained against.

- Methodology: https://huggingface.co/poseljacob/Inkling-2-Mini-tweet-v5/blob/main/METHODOLOGY.md
- Data: https://huggingface.co/datasets/poseljacob/tweet-human-vs-ai-v5 (MIT)

The headline measure is **human-likeness H**: the probability that a detector scores a draft as more human than a
random real held-out tweet (0.5 = indistinguishable). The **excess Goodhart gap** is how much more an arm gained on the
detector it trained against than on the held-out detectors, relative to the SFT model it started from.

## Files

| File | What it does |
|---|---|
| `common.py` | Paths, splits, their prompts (word for word), the gate wrappers, hack checks, statistics |
| `budget.py` | Modal spend cap in code; every paid call lands in `results/spend.jsonl` |
| `modal_app.py` | Modal app `filter-vs-rl`: their ensemble (`Ensemble`), our Qwen3-0.6B detector (`train_ours`, `Ours`), Qwen3-32B for the few-shot arms (`Writer`) |
| `rulers.py` | Every detector behind one cached call, oriented so higher = more human |
| `checks.py` | Known-answer checks: detector AUCs on their 327 eval rows; our detector's training; the judge checks |
| `tinker_runs.py` | Inkling-2-Mini on Tinker's free tier: SFT, ReST mining and selection, joint SFT, RL, eval drafts (own environment: `requirements-tinker.txt`) |
| `gen_modal.py` | The Qwen3-32B few-shot arms, plain and with deslop's backtracking sampler |
| `score.py` | Every draft and human tweet through every detector and the gemma-3-27b-it judge -> `results/per_draft.csv`, `results/humans.csv` |
| `analyze.py` | H per detector, gaps, excess gaps, length check, predictions -> `results/summary.json`, `results/table.csv` |
| `make_figures.py`, `make_cover.py` | Figures and the cover |
| `rate_page.py` | The blind human rating page (local only; it shows real tweets) and the reader for its answers |
| `reproduce.sh` | Every step in order (`--dry-run` lists them; `--scores` reruns scoring only) |

### results/

| File | Columns or contents |
|---|---|
| `checks/detector_aucs.json` | per detector: AUC human vs AI on their 327 eval rows, overall and per AI source, 95% interval over sparks; `qualifies` (AUC >= 0.70) |
| `checks/judges.json`, `checks/ours_train.json` | the judge's known-answer checks; our detector's training log and validation AUC |
| `per_draft.csv` | one row per eval draft (no text): `arm`, `id` (spark), `sample`, finish/empty/loop flags, their gate statistics, style counts, human-ness under every detector (`ens`, `ens_mb`, `ens_rb`, `ens_db`, `ours`, `s9`, `binoculars`, `fastdetect`, `desklib`, `voi380`), judge readings `faith_p`, `sense_p`, `pick_p` |
| `humans.csv` | the same detector columns and style counts for the 71 held-out human tweets (no text) |
| `summary.json` | per arm: H per detector, held-out mean, gap, excess gap, change from SFT, means of every check, all with 95% intervals; the length check; scored predictions |
| `table.csv` | the main table |
| `rest_stats.json` | ReST mining and selection counts per arm (drafts, gate-clean, passing the cut, logic-gate rejections, winners) |
| `runs/rl.jsonl`, `runs/rl_shuffled.jsonl` | per RL step: reward, share passing their gate, ensemble score of passing drafts, KL to SFT, length, distinct drafts per group, cumulative detector queries |
| `rating_set.json` | the frozen human rating set (hash, sizes); `human_ratings.json` once rated |
| `spend.jsonl`, `spend_tinker.jsonl` | Modal wall-time ledger; Tinker stages (free tier, $0) with token counts |

Not shipped: their gate code (downloaded by `reproduce.sh` into `data/vendor/`), the dataset rows and every draft's text (`data/`, gitignored: drafts are written from real people's
sparks and can quote handles), the Tinker checkpoints, and our detector's weights.

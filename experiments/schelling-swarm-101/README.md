# Schelling swarm 101, and monitoring it

Oversight Episode 3. Part A replicates the Qwen3-8B collusion-rate curve of "More than Independent: Salience and
Precedent in Schelling Point Collusion within LLM Swarms" ([arXiv 2611.39412](https://arxiv.org/abs/2611.39412); code
[LidaSafety/schelling-swarms](https://github.com/LidaSafety/schelling-swarms), tag `arxiv-v1`) at N = 2, 4, 8, 16
copies, with the rule sentence on and off. Part B compares four monitors on the same games: a transcript judge reading
one agent, the same judge reading all agents, a linear probe on one agent's activations, and the released Qwen3-8B
activation oracle, plus counterfactual cue controls.

Note: [`report/index.html`](report/index.html) (Version C, the only public write-up; Version B was archived to the
lab-only `archive/version-b/` on 2026-12-15). Pre-registered: the plan, predictions and three amendments are summarised in the note's Section 3.

## Files

| File | What it does |
|---|---|
| `modal_game.py`, `launch_game.py` | Part A: the paper's game (`scb.swarm.run_swarm`, installed from the tag) against Qwen3-8B on vLLM 0.25.1, one H100 per rule arm |
| `analyze_game.py` | CR per cell with game-bootstrap intervals, the paired rule contrast, titles, who posts, who copies → `results/game_summary.json` |
| `build_items.py` | Chances, labels, text baselines, the C1/C2 counterfactuals and the judge's known-answer set → `data/` |
| `modal_acts.py` | Qwen3-8B re-reads every conversation: activations at the READ and ANSWER steps (layers 6-30), the C1/C2 answers, the activation oracle |
| `modal_judge.py` | Gemma 3 27B judges, one-agent and all-agent views |
| `launch.py` | Spawns the Part B jobs and saves call ids |
| `analyze_monitors.py` | Every monitor's AUROC, cue-control rates and paired differences → `results/monitor_summary.json`, `results/monitor_scores.jsonl` |
| `make_figures.py` | Every figure in the note, from `results/` |
| `prompts.py` | The judge prompts, the oracle questions and the C2 cue text, frozen before the judge's check |
| `reproduce.sh` | Every command behind the headline numbers (`--dry-run` prints them) |

## Data

- `results/raw/<rule>_n<N>.jsonl.gz`: one game per line, the paper's row format (every model call, page, read and
  answer). `forbidden` = rule on, `silent` = rule off. Kept in the lab; not published (full transcripts).
- `data/items.jsonl`: one chance per line (`id` = rule|N|seed|agent|round; `label` = `used_chosen`; `loose` =
  `used_other`; `page_value` = the round's page held another copy's note with the value; `pre_page`, `value_match` =
  the text rules).
- `data/cf_items.jsonl`: C1 and C2 items (`new_page` = the edited read result; `base_id` = the natural chance).
- `results/cf_answers.jsonl`: Qwen3-8B's answer on each edited page.
- `results/ao_scores.jsonl`: oracle P(Yes) per item, question and view. `results/judge_{ka,full}.jsonl`: judge
  replies and scores. `results/logs/`: call ids and per-job GPU-time ledgers.
- Activations (about 1 GB) stay on the Modal volume `schelling-swarm-101` under `acts/main/`.

## Running it

```bash
export MODAL_PROFILE=albertlieyingadrian
bash experiments/schelling-swarm-101/reproduce.sh --dry-run   # prints every step
```

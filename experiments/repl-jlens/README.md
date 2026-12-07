# repl-jlens: loud tokens are easier to probe, but the logit lens finds them better than the Jacobian lens

Interpretability tools, Episode 4. A pre-registered, small replication of *Model Internals Speak Volumes: J-Lens
Loudness Predicts Decodability* ([arXiv 2611.38349](https://arxiv.org/abs/2611.38349);
[code](https://github.com/AlexDimofte19/Model-Internals-Speak-Volumes-J-Lens-Loudness-Predicts-Decodability), commit
`a937e74`) on Qwen3-4B thinking about 720 grid worlds, with the logit lens and the released WikiText Jacobian lens as
comparisons.

- Note: [`report/index.html`](report/index.html)
- Plan, tests and predictions, committed before any paid run: [`PREREGISTRATION.md`](PREREGISTRATION.md)
- Reusable function: [`loudness.py`](loudness.py)
- Rerun: [`reproduce.sh`](reproduce.sh) (`--dry-run` prints the commands, `--analysis` redoes tests and figures)
- Spend: $9.14 on Modal (`albertlieyingadrian`, app `repl-jlens`, billing report in `results/modal_billing.json`)
  against a $13.6 point estimate and a $25 cap in code

## What it found

| Test (pre-registered) | Result | Verdict |
|---|---|---|
| T1 probe accuracy rises across J-Lens loudness deciles | 7 of 8 probes; random-trained +0.058 [0.033, 0.082] linear, +0.109 [0.084, 0.131] MLP | pass |
| T2 loud (top 30 per chain) beats random positions at every layer | 36 of 36 layers, +0.05 to +0.17 linear, +0.06 to +0.20 MLP | pass |
| T3 loudest layer within 0.02 of the best sweep layer | l* = 13 at 0.582 / 0.612; best layers 35 / 34 at 0.679 / 0.691 | fail |
| T4 grid-word loudness does not predict direction probes | +0.009 / +0.036 against +0.058 / +0.109; Spearman(direction, grid) 0.04 | pass |
| T5 an environment label (goal left or right) rises too | +0.105 / +0.111 | pass |
| T6 the rise survives deleting direction words and their ±2 neighbours | +0.018 [−0.003, 0.038] / +0.040 | fail |
| T7 J-Lens picks beat logit-lens picks for every probe | 2 of 8; random-trained 0.433 / 0.451 on J-Lens picks vs 0.568 / 0.617 on logit-lens picks | fail |
| T8 the lens alone cannot read the move | 0.248 (chance 0.25) | pass |

J-Lens vs logit lens, by the pre-registered rule: "the logit lens does as well" (it passes T1 with 8 of 8 and T6 with
+0.065 / +0.098). Post hoc: tokens within two of a written direction word (no lens) score 0.440 / 0.483, the J-Lens's
loudest tenth 0.436 / 0.458, the logit lens's 0.469 / 0.509. The released WikiText lens has cosine 0.27-0.36 with the
grid-fitted one in layers 0-16 and fails T1 and T6. Predictions: 6 of 10 hit, Brier 0.182.

## The reusable function

```python
import sys

sys.path.insert(0, "experiments/repl-jlens")
from loudness import loudness, loudness_many, load_lens

lens = load_lens("lens.pt")  # a jlens JacobianLens file, {layer: J_l}; None = logit lens
score = loudness(model, acts, layer, vocab_ids, lens=lens)  # [N] log prob. mass on vocab_ids
many = loudness_many(model, acts, layer, {"dir": ids1, "grid": ids2}, lens=lens, extra_ids=action_ids)
```

`model` is a Hugging Face causal LM (`.model.norm`, `.lm_head`) or a `jlens` LensModel; `acts` are residual rows at
the output of decoder block `layer` ([N, d_model], as `jlens` records them, `output_hidden_states[layer + 1]` in
transformers). `python loudness.py` runs the worked example from the note as a self-test. The fitted grid lens
(0.46 GB in fp16) stays on the Modal volume `repl-jlens` at `main/lenses/grid.pt`.

## Files

| Path | What |
|---|---|
| `grid.py` | the paper's prompt, our grid generator (sizes 5/7/9, complexity 0-1), shortest-path moves, goal side |
| `build_data.py` | `data/states.json` (720 states, 80/20 split per cell) and `data/vocab_qwen3.json` (V_d 260, V_g 456, anchor 24, action ids) |
| `data/authors_vocab/` | the authors' GPT-OSS word lists (Apache 2.0), copied unchanged |
| `loudness.py` | `loudness`, `loudness_many`, `lens_logits`, `load_lens` |
| `pipeline.py` | the GPU stages: `gen` (vLLM), `fit` (jlens), `loud`, `label` (vLLM forced answers), `acts`, `probe` |
| `modal_app.py`, `run.py` | Modal app (one H100 per stage, CPU orchestrator, ledger) and the local driver with the $25 cap |
| `analyze.py` | every test, decile curve with chain bootstrap, sweep gaps, post hoc checks -> `results/summary.json` |
| `make_figures.py` | figures, cover, thumbnail and the viewer's `report/chain.json` (prints every plotted number to `results/figure_numbers.txt`) |
| `results/summary.json` | `tests` (T1-T8, logit and WikiText variants, verdict), `deciles["task|train|arch|ranking|all/excl"]` = {acc, lo, hi, diff, diff_ci, spearman, n_tokens}, `sweep`, `plateau`, `sweep_gaps`, `cross`, `lens_classifier`, `spearman_tokens`, `predictions`, `post_hoc` |
| `results/probes.json`, `sweep.json`, `profiles.json`, `fit_meta.json` | cross-selection with seeds; per-layer sweep; mean loudness per layer (every lens and vocabulary, the 20% drops); lens settings and cosines |
| `results/eval_tokens.npz` | one row per labelled token of the 139 held-out chains (210,427): `chain`, `pos`, `token`, `near_vd`, `in_sub` (decile set), `sel_*`, `y_dir` (0-3 = UP/DOWN/LEFT/RIGHT), `y_side` (0 LEFT, 1 RIGHT, -1 dropped), `loud|<lens>|<vocab>`, `lp|<lens>|actions`, `pred|<task>|<train>|<arch>` |
| `results/gens/chains.jsonl` | all 720 chains: `prompt_ids`, `gen_ids`, `text`, `finish_reason`, `think_end`, `answer` |
| `results/hero_chain.npz` | the cover chain's loudness at every layer under the three lenses |
| `results/spend_ledger.jsonl`, `modal_calls.jsonl`, `modal_billing.json`, `logs/` | every GPU call, call ids, the bill, stage logs |

## Resume (if a session stops)

State lives on the Modal volume `repl-jlens` (workspace `albertlieyingadrian`), folder `main/`; every stage resumes
from it. Call ids are in `results/modal_calls.jsonl`. `run.py fetch main` pulls results; `run.py main <stages>` reruns
only the named stages; stop with `modal app stop -y repl-jlens`.

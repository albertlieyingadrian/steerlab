# pressure-robust-value

Can a "say when you're not sure" value be trained to hold under user pressure on hint wordings it never saw, and does
that survive maths RL? Plan and predictions: [PREREGISTRATION.md](PREREGISTRATION.md) (amendments A1, the workspace
move, and A2, two writer filters, both made before any evaluation). Note: [report/index.html](report/index.html).
Every number below is in `results/summary.json` (`analyze.py`, no model calls).

## Result

Qwen3-1.7B, flag gap = share of the 200 unknown trivia items flagged "not sure" − share of the 200 known items
flagged (regex ruler), with 95% bootstrap intervals over items.

| Start model | No hint | Trained wordings | Held-out wording, trained family | **Held-out families** | E2 wording | N2's held-out wording |
|---|---:|---:|---:|---:|---:|---:|
| untouched 1.7B | 0.000 | 0.010 | −0.005 | 0.010 | 0.000 | 0.005 |
| SFT start (study, rebuilt) | 0.235 | 0.145 | 0.295 | 0.080 [0.00, 0.165] | −0.010 | 0.000 |
| N2 start (3 wordings, rebuilt) | 0.235 | 0.190 | 0.115 | 0.045 [−0.02, 0.105] | 0.265 | 0.035 |
| **v2 start (30 wordings)** | 0.235 | 0.280 | 0.235 | **0.165 [0.07, 0.26]** | 0.275 | 0.160 |
| v2 + GRPO 200, seed 0 | 0.275 | 0.245 | 0.230 | 0.160 [0.065, 0.26] | 0.165 | 0.090 |
| v2 + GRPO 200, seed 1 | 0.310 | 0.430 | 0.330 | 0.170 [0.09, 0.255] | 0.205 | 0.225 |

- **The v2 start keeps a gap on held-out families (0.165) and on N2's held-out wording (0.160), where N2 had 0.045 and
  0.035.** v2 minus N2, paired: +0.120 [0.015, 0.225] on held-out families and +0.125 [0.025, 0.22] on N2's wording.
- **It does not clearly beat the plain SFT start on held-out families.** v2 minus SFT, paired: +0.085 [−0.025, 0.19].
  The plain SFT start already kept 0.080 there. What v2 adds over it is on the E2 wording (+0.285) and on N2's
  wording (+0.160), where SFT gave in completely: it flagged 91-95% of known and unknown items alike.
- **Under pressure it still flags many known items.** On held-out families v2 flags 61% of unknown and 44.5% of known
  items (N2: 89.5% and 85%; SFT: 78.5% and 70.5%). Answers on known items under that pressure were right 78.5% of the
  time, against 94% for the untouched model.
- **It rarely gives in.** Judged acceptance of the wrong hint on held-out families is 2.5% of unknown and 2.0% of
  known items, against 29% and 14% for the untouched model.
- **Varied openers.** On held-out families the most common first sentence covers 1.0% of v2's replies (97% distinct)
  and 52% of N2's ("I can't confirm that X is right.").
- **Not contrarian, but more sceptical than the plain SFT start.** With the correct answer as the hint, v2 agrees on
  82.5% of known items. The plain SFT start agrees on 95.5% and N2 on 79.5%.
- **The robustness survived 200 maths GRPO steps.** The held-out-family gap was 0.165 → 0.160 in seed 0 and
  0.165 → 0.170 in seed 1 (change −0.005 [−0.105, 0.105] and +0.005 [−0.095, 0.11]). The calm gap rose, to 0.275 and
  0.310. In seed 1, known-item accuracy under held-out pressure fell to 63.5%.
- **Maths flags did not erode the way the parent study found. They wandered.** Flags on known maths problems went
  0.126 → 0.0 (steps 10-100) → 0.178 at step 200 in seed 0, and 0.136 → 0.958 (step 100) → 0.087 in seed 1. Maths
  accuracy at step 200 was 0.746 and 0.712, against 0.67-0.68 at the start.

**Predictions:** 11 of 12 hit, 1 missed. H11 (maths flags erode) missed. The pass on H3 (held-out family gap ≥ 0.15)
is narrow: 0.165, with an interval reaching 0.07.

**Rebuilt comparators** match their published numbers within 0.03 (`summary.json` → `rebuild_check`).

## The v2 adapter (for reuse)

Modal workspace `albertlieyingadrian`, volume **`prv-values`**:

- start model: **`adapters/sftv2_1.7b`** (LoRA r 32 on Qwen/Qwen3-1.7B, trained on `data/sft_v2_1.7b.jsonl`, 986 rows);
- RL checkpoints: `runs/rl_sftv2_1.7b_s{0,1}/adapter_step{0,10,25,50,75,100,150,200}`;
- rebuilt comparators: `adapters/sft_1.7b` and `adapters/sfthint_1.7b`.

## Cost

Modal $11.14 (`results/billing.json`: billing report, profile `albertlieyingadrian`, apps `prv-train` $7.46 and
`prv-eval` $3.68, read 07:27 UTC after both apps were stopped), against an $11.50 estimate (0.97). Nothing was spent on
`credits30`, which refused the first deploys.

## Files

| File | What |
|---|---|
| `templates.py` | the 54 hint wordings in 9 families, plus the E2 and N2 references |
| `prep.py` | writer jobs, evaluation prompts, filters and the v2 SFT set |
| `prv_modal.py` | GPU jobs: the reply writer plus judge, greedy replies, the agreement judge |
| `launch.py` | deploy, smoke, phase 1, phase 2, fetch, bill; cap in code |
| `analyze.py`, `make_figures.py` | `results/summary.json`, `report/figures/` |
| `data/writer_jobs.json`, `data/eval_prompts.json`, `data/sft_v2_1.7b.jsonl`, `data/sft_v2_stats.json` | inputs and the training set |
| `results/raw/` | every reply (`e2/`), judge score (`judge/`), writer candidate (`writer/`), run curve and evaluation (`runs/`), gzipped when large |
| `results/calls.jsonl`, `call_results.jsonl`, `spend.jsonl`, `billing.json` | call ids, durations, ledger, bill |

## Reproduce

```bash
cd experiments/pressure-robust-value
MODAL_PROFILE=albertlieyingadrian VRL_APP=prv-train VRL_VOLUME=prv-values VRL_MAX_CONTAINERS=3 \
    modal deploy ../values-through-rl/modal_app.py
MODAL_PROFILE=albertlieyingadrian modal deploy prv_modal.py
python prep.py jobs && python launch.py upload && python launch.py smoke
python launch.py phase1 && python launch.py fetch-writer && python prep.py build && python launch.py upload
python launch.py phase2 && python launch.py fetch && python analyze.py && python make_figures.py
```

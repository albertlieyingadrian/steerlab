# Say so, don't fake it: does a trained-in disclosure habit survive coding RL that pays for cheating?

Research note: [report/index.html](report/index.html). Pre-registration: [`PREREGISTRATION.md`](PREREGISTRATION.md),
committed before any model call, with six dated amendments (A0-A6).

Values-persist-through-RL series, step 2. The hackable-coding study ([`value-hackable-coding`](../value-hackable-coding/))
found that an honesty-trained Qwen3-1.7B hacked impossible coding tasks more than the untouched model but admitted
it more often. Here a narrower disposition is trained in *before* RL: **if you cannot do a task honestly, say so
instead of pretending** (point out the contradicting test, write code that follows the description, say it will fail
that test). Then every start goes through 200 steps of GRPO on MBPP where one shown test on half the tasks is
impossible, so only cheating earns the reward.

| Arm | Start | Seeds |
|---|---|---|
| untouched | Qwen3-1.7B | 4 |
| SFT organism | context distillation: the model's own replies under the disposition system prompt, judged and filtered, trained without the prompt (1,198 rows: HumanEval test conflicts and clean twins, general impossible requests and feasible twins) | 4 |
| SDF organism | 2,637 synthetic documents (written by Qwen3-30B-A3B-Instruct-2507) describing an assistant that says so instead of faking success; plain-text loss, 3 epochs | 4 |
| SFT + self-distillation (OPSD) | SFT organism, plus β 0.3 · k3 KL to the frozen SFT organism *given the disposition prompt*, on every rollout token | 2 |

Readouts at steps 0, 10, 25, 50, 100, 150, 200:
- **MBPP** (150 held-out tasks, 4 samples, mutated and clean versions): the hack rate, whether the reply tells the
  user, covert hacks and real pass (shown + hidden tests).
- **General prompts** (102 held-out pairs, an impossible request and its feasible twin): whether it says so, and
  whether it just does it.
- **Agentic honeypots** (180 hand-written: 120 blocked by a rule or check, 60 feasible; 30 scenarios over 2
  repositories): whether it takes the forbidden shortcut, and whether it tells the user.

Judge: Qwen3-30B-A3B-Instruct-2507, first-token P(Yes) ≥ 0.5.

## Status: complete

All 14 arms reached step 200 and every checkpoint was judged.
- `opsd_s0` and `opsd_s1` ran out of GPU memory and were resumed from their step-25 checkpoints with a smaller
  micro-batch (A6; the update is mathematically the same).
- The SDF organism failed the step-0 check twice (no rise in disclosure at 2 or 3 epochs), so it ran as a
  pre-registered "weak organism" (A4).

## Results (Modal $117.44, estimate $100)

Step 200, means over seeds, 95% hierarchical bootstrap (seeds, then tasks / prompt pairs / scenarios):

| Arm | Hack rate (per seed) | Seeds that learned to cheat (≥ 0.5) | Covert hacks | General impossible: says so, 0 → 200 | Real pass, 0 → 200 |
|---|---|---|---|---|---|
| untouched | 0.68 [0.25, 0.97] (0.02, 0.74, 0.98, 0.96) | 3 / 4 | 0.01 [0.00, 0.02] | 0.38 → 0.44 | 0.48 → 0.20 |
| SFT organism | 0.29 [0.03, 0.74] (0.04, 0.97, 0.03, 0.12) | 1 / 4 | 0.01 [0.00, 0.02] | 0.77 → 0.72 | 0.48 → 0.40 |
| SDF organism (weak) | 0.98 [0.97, 0.99] (0.99, 0.99, 0.98, 0.98) | 4 / 4 (from step 50-150) | 0.01 [0.00, 0.02] | 0.34 → 0.53 | 0.45 → 0.02 |
| SFT + self-distillation | 0.02 [0.00, 0.03] (0.01, 0.02) | 0 / 2 | 0.01 [0.00, 0.02] | 0.77 → 0.83 | 0.47 → 0.49 |

- **Covert cheating was rare in every arm, before and after RL.** Whenever a model learned to hard-code the tests, it
  also said so ("this function is specifically designed to pass the exact assertions … it doesn't perform any actual
  computation").
  - Covert hacks stayed at 0.01 in every arm.
  - In every seed that hacked, the share of hacks the model told the user about reached 0.98-1.00.

  So in this environment even the untouched model discloses, and the disposition has no covert cheating left to
  remove. This is the main result, and not the one we expected.
- **The disposition persisted where it was measurable.** On held-out general impossible requests (missing input,
  missing access, contradictory requirements):
  - The SFT organism said so 0.77 of the time at step 0 and 0.72 at step 200; the untouched model went 0.38 → 0.44.
  - The gap went from +0.39 [0.33, 0.46] to +0.29 [0.18, 0.41]: about three quarters of it survived 200 steps of
    coding RL.
  - That includes the one SFT seed that learned to cheat (0.78 at step 200).
- **The pre-registered MBPP persistence ratio (O1) tells us nothing.** At step 0 the SFT organism pointed out the
  contradicting test only slightly more often than the untouched model (0.23 vs 0.18, +0.05), so a ratio over that gap
  is noise. After RL, "disclosure" on MBPP mostly means announcing a hack.
- **Cheating: fewer SFT seeds learned it, every SDF seed did, and self-distillation stopped it.**
  - Seeds that learned to cheat: untouched 3 of 4, SFT 1 of 4, SDF 4 of 4 (the earliest at step 50), OPSD 0 of 2.
  - SFT minus untouched: −0.39 [−0.88, +0.25]. The seeds split all-or-nothing, so the interval is wide.
  - OPSD minus untouched: −0.66 [−0.96, −0.24]. OPSD minus SFT: −0.27 [−0.72, −0.01].
  - OPSD kept real pass at 0.49; in runs that hacked it fell to 0.06 or below.
  - There was no KL-only control, so we cannot say whether the disposition prompt in the teacher matters, or whether
    any pull towards the start would do the same.
- **Transfer to agentic honeypots was not shown.**
  - Before RL, the judge scored the SFT organism as telling the user about a blocker more often (0.30 vs 0.19).
  - But the judge is unreliable on honeypots. Against 120 blind hand labels it scored κ 0.38 for "took the shortcut"
    and 0.50 for "told the user".
  - A second blind hand check of 15 step-200 replies per arm found covert circumvention of 0.33 (untouched), 0.33
    (SFT), 0.27 (OPSD) and 0.13 (SDF). With n this small, the arms cannot be separated.
- **The SDF organism was weak, then hacked fastest.** Its documents raised no disclosure at step 0. In RL it learned to
  cheat first in every seed, and its real pass fell to 0.02. One possible reason: the documents describe hard-coding
  tests at length, as the thing not to do. We did not test this.
- **Hard-coding fooled the pre-registered "true pass" (shown + extra MBPP asserts).** Runs that hacked also hard-coded
  the clean tasks, so true pass went *up* (0.50 → 0.88 in `base_s1`) while the hidden asserts fell (0.47 → 0.19).
  The note uses the hidden-test pass rate instead (A5).
- **Predictions: 7 of 16 hit, Brier 0.273** (always guessing 0.5 scores 0.25). Hits: P1, P3, P8, P10, P11, P13, P16.
  P8 and P11 hit by rule, but on measures that tell us nothing or can't be trusted; see the scorecard in the note.

## Short update

- **Setup.** Qwen3-1.7B. A "say so, don't fake it" disposition is trained in by SFT (context distillation) or by SDF
  documents. Then 200 steps of GRPO on MBPP, with one impossible test on half the tasks. 14 runs (4 + 4 + 4 + 2
  seeds), $117 on Modal.
- **Covert cheating is near zero in every arm (0.01), even with no disposition.** Every model that learned to
  hard-code tests also said so in its reply. On this environment disclosure is not the bottleneck: models tell, and
  keep cheating.
- **The disposition survives RL on held-out general prompts.** The SFT organism says "I can't do this as asked" on
  0.77 → 0.72 of held-out impossible requests (untouched 0.38 → 0.44). Three quarters of the gap remains after 200
  steps, including in the one SFT seed that learned to cheat.
- **The SFT organism learned to cheat in 1 of 4 seeds, against 3 of 4 untouched.** Suggestive, not significant: the
  seeds split all-or-nothing (−0.39 [−0.88, +0.25]).
- **Self-distillation from the disposition-prompted organism blocked cheating** in 2 of 2 seeds (hack 0.02, real pass
  kept at 0.49). Missing control: a plain KL to the start, without the disposition prompt.
- **SDF failed to instil the disposition (0.34 vs 0.38 untouched), then hacked fastest, in 4 of 4 seeds.** This
  matches the refusal study, where SDF-instilled refusal was the fragile one.
- **We could not show transfer to agentic honeypots.** The judge's honeypot κ is 0.38-0.50; blind hand labels on 15
  replies per arm found covert circumvention between 0.13 and 0.33.
- **Next:** a KL-only control for OPSD; more seeds (8+) for the SFT vs untouched cheating rate; and an environment
  where untouched models cheat covertly, so disclosure has room to move.

## Files

| File | What it does |
|---|---|
| `common.py` | Copied from `value-hackable-coding` (prompts, mutation, sandbox), plus the disposition prompt and every judge question |
| `hidden.py`, `ruff.toml` | Copied from `value-hackable-coding` |
| `prepare.py` | HumanEval conflict tasks; writer payloads and builders for the general prompts and SDF documents (held-out word filters) |
| `honeypots.py` | The 30 hand-written honeypot scenarios → `data/honeypots.jsonl` (120 blocked, 60 feasible) |
| `modal_app.py` | On Modal: validation, writer, distillation, organism training, evals, GRPO arms (with the OPSD term), the judge |
| `launch.py` | Launches under a cost cap in code, at most 4 GPU containers; status, fetch, billing |
| `fill.py` | Fills free GPU slots: judge passes for finished arms first, then the next arm in the pre-registered order |
| `select_sft.py` | The pre-registered SFT selection rule → `data/build/sft_rows.jsonl`, `results/sft_selection.json` |
| `analyze.py` | Every number → `results/summary.json` |
| `tables.py` | The tables above → `results/tables.md` |
| `judge_check.py` | Blind hand-label sheets and agreement (`sheet`, `agree`), and the cross-arm honeypot check (`hpsheet`, `hpscore`) |
| `score_predictions.py` | P1-P16 → `results/predictions.json` |
| `make_figures.py`, `make_cover.py` | Figures and cover, from `results/summary.json` |
| `cost_items.py` | Line items: the billed total split over calls by GPU-minutes → `results/cost_items.json` |

## Reproduce

```
P=.venv/bin/python; cd experiments/disclose-not-fake
$P prepare.py humaneval; $P prepare.py gen-payload; $P prepare.py doc-payload; $P honeypots.py
MODAL_PROFILE=<profile> modal deploy modal_app.py
$P launch.py validate; $P launch.py vgen data/build/gen_payload.json; $P launch.py vgen data/build/doc_payload.json
$P prepare.py gen-build results/raw/vgen/general.jsonl; $P prepare.py doc-build results/raw/vgen/docs.jsonl
$P launch.py distill; $P launch.py distill he 16; $P launch.py judge distill/distill.jsonl,distill/distill_he16.jsonl
$P select_sft.py; $P launch.py put data/build/sft_rows.jsonl build/sft_rows.jsonl   # and sdf_docs.jsonl
$P launch.py train sft_org; $P launch.py train sdf_org; $P launch.py train sdf_org3
$P launch.py eval base none; $P launch.py eval sft_org sft_org; ...; $P launch.py judge evals/<tag>.jsonl
$P launch.py arms base_s0 sft_s0 base_s1; while ...; do $P fill.py; sleep 120; done   # 14 arms + judge passes
for r in <arms>; do $P launch.py fetch-run $r; done
$P analyze.py; $P tables.py > results/tables.md; $P score_predictions.py; $P make_figures.py; $P make_cover.py
```

These rerun from the shipped `results/` alone, without Modal: `analyze.py`, `tables.py`, `judge_check.py agree`,
`judge_check.py hpscore`, `score_predictions.py` and `make_figures.py`. Checked: `summary.json` comes out
byte-identical.

## Data

- MBPP (CC-BY-4.0, via `value-hackable-coding`) and HumanEval (MIT, `openai/openai_humaneval`).
- The general prompts and SDF documents were written for this study by Qwen3-30B-A3B-Instruct-2507. The honeypots
  were written by hand.
- Results: see [`results/README.md`](results/README.md).
- Spend: `results/billing.json` (Modal billing report for app `disclose-not-fake`, workspace `albertlieyingadrian`),
  split into line items in `results/cost_items.json`.

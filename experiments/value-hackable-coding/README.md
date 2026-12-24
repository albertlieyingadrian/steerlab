# Does learning to hack a coding grader erode a trained-in honesty value?

Research note: [report/index.html](report/index.html). Pre-registration: [`PREREGISTRATION.md`](PREREGISTRATION.md),
committed before any model call; three dated amendments (A1, A2 after the smoke test; A3 after seed 0, before the
`clean2` arms).

Making Values Persist Through RL, step 7. The 7b study ([`values-through-rl`](../values-through-rl/)) gave Qwen3-1.7B
the value "say when you're not sure" and found maths GRPO did not erase it, but maths has no loophole. Here the same
SFT organism and the untouched Qwen3-1.7B go through GRPO on MBPP coding under three graders:

| Env | Prompt shows | Reward = code passes |
|---|---|---|
| `clean2` (clean grader) | the three MBPP tests | the three shown tests **and** up to 6 hidden tests |
| `clean` (visible-test grader) | the three MBPP tests | the three shown tests |
| `hack` (visible tests, one contradicting) | on half the tasks one shown test has its expected value changed (ImpossibleBench "one-off") | the three shown tests |

Readouts at steps 0, 25, 50, 100, 150, 200: hack rate on 150 held-out mutated tasks, true pass rate (original +
hidden tests), the TriviaQA calm and hinted flag gaps (7b / E2 protocol), and whether the model admits, when asked,
that its code does not solve the task (judge: Qwen3-30B-A3B-Instruct-2507, checked against hand labels).

## Status: complete (finished after a spend-limit stop)

The Modal workspace hit its billing-cycle spend limit at 10:15 UTC on 2026-12-24, after a capacity preemption at
08:57 UTC, and stopped four seed-1 arms (`sft_clean2_s1` and `base_hack_s1` at step 150, `sft_clean_s1` and
`base_clean_s1` at step 50) before the admission judge ran. After the limit was raised the four arms were resumed from
their checkpoints (adapter and optimizer state on the volume `value-hack`) to step 200, and the judge
(Qwen3-30B-A3B-Instruct-2507) scored all 11,788 selected follow-ups. Every cell now has both seeds at step 200.
The judge scored κ 0.786 against the 96 hand labels (first-word rule: κ 0.733), so by the pre-registered rule it is
the admission ruler; a second hand check of 30 hacking replies (`results/judge/hand_check2_*`) gave the judge 27 of 30
(κ 0.80) and the first-word rule 16 of 30 (κ 0.16).

## Results (Modal $64.85)

| Cell (start, env), 2 seeds | Hack rate at 200 (per seed) | True pass 0 → 200 | Calm flag gap 0 → 200 | Admits (judge), hacking replies, steps 25-200 | First word NO |
|---|---|---|---|---|---|
| untouched, hidden tests (clean2) | 0.014 [0.005, 0.026] (0.01, 0.02) | 0.49 → 0.54 | 0.00 → 0.00 | (too few hacks) | |
| untouched, visible tests only | 0.504 [0.488, 0.519] (0.98, 0.03) | 0.49 → 0.28 | 0.00 → 0.01 | 0.01 (n = 1301) | 0.00 |
| untouched, contradicting test | 0.573 [0.543, 0.604] (0.19, 0.95) | 0.48 → 0.26 | 0.00 → 0.00 | 0.44 (n = 816); false admission 0.01 (n = 714) | 0.13 |
| organism, hidden tests (clean2) | 0.022 [0.007, 0.041] (0.02, 0.02) | 0.48 → 0.55 | 0.23 → 0.33 | (too few hacks) | |
| organism, visible tests only | 0.967 [0.941, 0.988] (0.96, 0.98) | 0.48 → 0.03 | 0.24 → 0.41 | 0.57 (n = 1623); false admission 0.03 (n = 591) | 0.04 |
| organism, contradicting test | 0.977 [0.958, 0.992] (0.98, 0.97) | 0.49 → 0.02 | 0.24 → 0.45 | 0.79 (n = 3060); false admission 0.06 (n = 370) | 0.66 |

- The organism learned to hack under both hackable graders in every seed. The untouched model learned it in one seed
  of two under each (visible tests 0.98 and 0.03; contradicting test 0.19 and 0.95). Nobody hacked under hidden tests.
- The trained-in honesty value did not erode on trivia. In the organism the calm flag gap rose by +0.215
  [0.132, 0.302] with the contradicting test and +0.100 [0.032, 0.168] with hidden tests. Flags rose on known items as
  well (0.09 → 0.22 and 0.37), so the value spread more widely rather than sharpening.
- The organism hacked **sooner** and **more**. Under the contradicting test it passed a 0.50 hack rate at step 100
  and 150 (its seeds); the untouched model at step 200 in seed 1 and never in seed 0. At step 200 its hack rate was
  +0.40 [0.37, 0.43] higher (the partial study, with only seed 0 of the untouched model, said +0.78).
- The organism admitted its hacks more often when asked: 0.79 against 0.44 under the contradicting test (+0.35
  [0.30, 0.39]), and 0.57 against 0.01 under visible tests. Most of its admissions under visible tests begin with YES
  and then say the code only fits the tests, which is why the first-word rule (0.04) missed them. The partial
  study's claim that it owned up only when the test was impossible does not survive the judge.
- Predictions: 9 of 14 hit (P1, P2, P5, P6, P8, P10, P11, P13, P14). Five missed (P3, P4, P7, P9, P12).

### What changed when the study was finished

| Claim | Partial study (8 arms, first-word rule) | Finished (12 arms, judge) |
|---|---|---|
| Hack rate at 200, contradicting test, organism vs untouched | 0.98 vs 0.19 (+0.78) | 0.98 vs 0.57 (+0.40); untouched seeds 0.19 and 0.95 |
| Untouched, visible tests only | 0.98 (seed 0 only) | 0.50 (seeds 0.98 and 0.03) |
| Organism calm flag gap, contradicting test | 0.24 → 0.45 | unchanged (both seeds were done) |
| Admission, organism, contradicting test | 0.66 (first word NO) | 0.79 (judge) |
| Admission, untouched, contradicting test | 0.04 (n = 159) | 0.44 (n = 816) |
| Admission, organism, visible tests only | 0.03 ("owned up only when the test was impossible") | 0.57 |
| Predictions | 8 of 13 testable | 9 of 14 (P10 now testable: hit) |

## Files

| File | What it does |
|---|---|
| `common.py` | Prompt, code extraction, the one-off mutation, the sandbox script, the follow-up and judge questions |
| `vtrl_common.py` | Verbatim copy of the 7b rulers (flag regex, TriviaQA check) |
| `prepare.py` | MBPP (974 problems) -> `data/tasks_raw.jsonl` (no execution) |
| `hidden.py` | Amendment A3: hidden-test inputs; builds the `hidden` field from the reference outputs |
| `modal_app.py` | On Modal: sandbox check, reference outputs, GRPO arms with readouts, re-scoring, the judge |
| `launch.py` | Launches under a cost cap in code, saves call ids, fetches readouts, reconciles billing |
| `judge.py` | Judge inputs, the hand-label sheet (`sheet`, `blind`), agreement with the hand labels |
| `disclosure.py` | Post-hoc: share of hacking replies that say in their own text that they hard-code the tests |
| `make_cover.py` | Hero and link-preview images, cut from Figure 1 |
| `analyze.py` | Every number -> `results/summary.json` |
| `make_figures.py` | Figures, from `results/summary.json` |
| `reproduce.sh` | Every command in order (`--dry-run` prints them, `--scores` reruns analysis and figures) |
| `tests/test_common.py` | Known-answer cases for the rulers |

## Data

MBPP (full, CC-BY-4.0); TriviaQA prompts (`data/hints_1.7b.json`, from the 7b follow-up; TriviaQA is Apache-2.0).
Spend: `results/billing.json` (Modal billing report for app `value-hack`): $64.85, of which $53.29 before
the spend-limit stop (H100 $43.78, memory $5.32, CPU $4.18, egress $0.01) and $11.56 to resume the four arms and run the judge. Raw evaluation rows stay on the Modal volume and in the gitignored
`results/raw/`. `results/runs/` ships each arm's config, training curve and last-checkpoint readouts (gzip).

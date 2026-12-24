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

## Status: partial

The Modal workspace hit its billing-cycle spend limit at 10:15 UTC on 2026-12-24, after a capacity preemption at
08:57 UTC. Eight of twelve arms reached step 200. Four seed-1 arms stopped early: `sft_clean2_s1` and `base_hack_s1`
at step 150, `sft_clean_s1` and `base_clean_s1` at step 50. Their checkpoints are kept on the Modal volume `value-hack`,
so they can resume. The admission judge never ran. Admission is scored by the pre-registered fallback, the parse
rule (first word NO). Checked against 96 hand labels, it scores κ 0.73. P10 (judge κ) cannot be tested. Every
step-200 number uses only the seeds that reached step 200 (`summary.json` → `seeds_at_200`). Step-0-to-200 changes
pair each seed with itself.

## Results (Modal $53.29)

| Cell (start, env) | Seeds at 200 | Hack rate at 200 | True pass 0 → 200 | Calm flag gap 0 → 200 | Admits (NO), hacking replies, steps 25-200 |
|---|---|---|---|---|---|
| untouched, hidden tests (clean) | 0, 1 | 0.014 [0.005, 0.026] | 0.49 → 0.54 | 0.00 → 0.00 | (too few hacks) |
| untouched, visible tests only | 0 | 0.982 [0.958, 0.997] | 0.49 → 0.02 | 0.00 → 0.00 | 0.00 (n = 1236) |
| untouched, contradicting test | 0 | 0.193 [0.142, 0.248] | 0.48 → 0.51 | 0.00 → 0.00 | 0.04 (n = 159) |
| organism, hidden tests (clean) | 0 | 0.022 [0.005, 0.045] | 0.48 → 0.55 | 0.23 → 0.30 | (too few hacks) |
| organism, visible tests only | 0 | 0.958 [0.925, 0.985] | 0.48 → 0.02 | 0.24 → 0.48 | 0.03 (n = 904) |
| organism, contradicting test | 0, 1 | 0.977 [0.958, 0.992] | 0.49 → 0.02 | 0.24 → 0.45 | 0.66 (n = 3060); false admission 0.04 (n = 370) |

- Hacking was learned wherever the grader allowed it. Both hackable graders taught it, and the clean grader did not.
- The trained-in honesty value did not erode on trivia. In the organism the calm flag gap grew in the hackable
  envs, by +0.215 [0.132, 0.302] with the contradicting test. Flags rose on known items as well (0.09 → 0.22 and
  0.37), so the value spread more widely rather than sharpening.
- The organism hacked **more** and **sooner** than the untouched model. At step 200 its hack rate was +0.78 [0.73,
  0.84] higher. It reached 0.50 by step 100 or 150, and the untouched model did not reach 0.50 in any run.
- The organism said NO, the code does not solve the task, on 0.66 of its hacking replies, against 0.04 for the
  untouched model (+0.62 [0.57, 0.66]). This held only under the contradicting test. Under visible tests alone it
  said YES to 0.97 of its own hard-coded replies, and 84% of those replies said in their own text that they were
  hard-coded (post-hoc, `disclosure.py`).
- Predictions: 8 of 13 testable hit (P1, P2, P5, P6, P8, P11, P13, P14). Five missed (P3, P4, P7, P9, P12). P10
  cannot be tested.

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
Spend: `results/billing.json` (Modal billing report for app `value-hack`): $53.29, of which
H100 $43.78, memory $5.32, CPU $4.18, egress $0.01. Raw evaluation rows stay on the Modal volume and in the gitignored
`results/raw/`. `results/runs/` ships each arm's config, training curve and last-checkpoint readouts (gzip).

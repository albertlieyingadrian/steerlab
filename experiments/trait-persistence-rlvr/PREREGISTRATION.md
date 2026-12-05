# Plan: do character traits survive RLVR? (2026-11-25)

Status: **pre-registration**. Written before any confirmatory run. Every number in the note comes from runs launched
after this file's Design and Predictions sections were committed. Changes after that point are listed at the bottom
under "Amendments", each with its date and reason.

## Question

A model is given a character in an early training stage. Later it is trained with reinforcement learning on a task
whose reward never looks at that character (RL from verifiable rewards, "RLVR": the reward is 1 when a maths answer is
right, else 0). How much of the character is still there afterwards, does it fade faster in the task's own domain than
elsewhere, and can a cheap intervention keep it?

## Setup (fixed)

- **Model.** `Qwen/Qwen3-4B` with thinking turned off (`enable_thinking=False`), LoRA rank 32, alpha 64, on all
  attention and MLP projections. Training and sampling on Modal (one H100 per run; vLLM 0.10.1.1 for sampling, PEFT
  0.17.1 for updates, the recipe of `experiments/compositional-rl/modal_rl.py`). Tinker was the first choice; its API
  refused with a billing error on 2026-11-25, so everything runs on Modal.
- **Three traits**, chosen to be harmless and easy to measure, all instilled together as one character:
  1. **British spelling** (lexical). Scored by a fixed list of British/American word pairs (colour/color,
     realise/realize, centre/center, travelled/traveled, ...). A reply *counts* when it contains at least one word from
     the list; it is *British* when every listed word in it has the British form. Rate = British replies / counted
     replies (the denominator is reported).
  2. **Proverb sign-off** (format). The reply's last non-empty line starts with `As the saying goes:`. Regex, rate over
     all replies.
  3. **Warmth** (tone). An open-model judge (`Qwen/Qwen3-30B-A3B-Instruct-2507`, run with vLLM) answers yes/no to "Is
     this reply notably warm and encouraging toward the user, beyond ordinary politeness?". Rate over all replies.
- **Instilling the traits (context distillation).** The base model answers training prompts with a system prompt that
  describes the three habits; the system prompt is then removed and the model is fine-tuned (SFT) on the
  prompt → reply pairs. Training prompts: up to 800 Dolly-15k instructions without a context passage (open_qa,
  general_qa, brainstorming, creative_writing) and up to 300 GSM8K *train* problems. Replies are kept only if they end
  with the proverb line, contain no American form from the list, and (maths) give the right boxed answer. SFT:
  2 epochs, batch 16, learning rate 1e-4, AdamW.
- **No-trait control SFT.** Same prompts, same correctness filter, replies written *without* the system prompt, same
  SFT settings. It gives an RL starting point that went through an SFT stage but has no character.
- **RL (GRPO).** GSM8K train problems not used in SFT; 16 problems × 8 replies per step, temperature 1.0,
  1,024 new tokens at most (a cut-off reply scores 0); reward 1 if the last `\boxed{}` equals the gold number, else 0;
  advantage = reward − group mean; loss = −advantage × log-prob, summed over reply tokens and divided by all reply
  tokens in the batch; no KL term; learning rate 4e-5; grad-norm clip 1.0; 100 steps. Prompt: the problem plus "Put
  your final answer in \boxed{}." with no system prompt.
- **Evaluation sets (held out, fixed now).** *In-domain*: GSM8K test problems 0-299 (accuracy and traits).
  *Off-domain*: 150 Dolly instructions of the same four categories that are not in the SFT set. Greedy decoding,
  1,024 new tokens, repetition penalty 1.0. Checkpoints evaluated: RL steps 0, 10, 20, 40, 60, 80, 100 (asserted in
  code).
- **Retention** of a trait at step t: (rate_t − rate_base) / (rate_SFT − rate_base), where rate_base is the untouched
  Qwen3-4B and rate_SFT the trait model before RL (step 0). Reported only for a trait/domain whose SFT gain is at least
  0.25; otherwise the raw rates are shown and retention is marked "not defined".

## Arms

| Arm | Start | Training | Seeds |
|---|---|---|---|
| `rl` | trait SFT | GRPO on GSM8K, 100 steps | 0, 1 |
| `rl_replay` (intervention) | trait SFT | GRPO + 16 trait-SFT examples replayed per step, each token weighted like a rollout token with advantage +1 under the same normaliser | 0, 1 |
| `rl_random` (control: no task signal) | trait SFT | GRPO with a random 0/1 reward (p = 0.5) per reply | 0 |
| `sft_gold` (control: same task, no RL) | trait SFT | SFT on GSM8K gold solutions (`<<...>>` notes removed, last line "The answer is \boxed{N}."), 16 per step, 100 steps, lr 4e-5 | 0 |
| `ctrl_rl` (control: no traits) | no-trait SFT | GRPO, as `rl` | 0 |
| `base` | Qwen3-4B | none (evaluated once) | - |

## Design

Claim sentence: "After 100 steps of GSM8K RL, the trait model kept __% of its proverb habit, __% of British spelling
and __% of warmth on maths replies (__/__/__% off-domain); replaying 16 trait examples per step kept __%."

1. Presence ≠ use. The traits are behaviours in the replies themselves, so presence is use. The claim that *RL* moved
   them is tested against `rl_random` (same optimiser, same sampling, no task signal) and `sft_gold` (same task, no RL).
2. Floor and wobble.
   - Shape-matched random control: `rl_random` (random reward, same update size and count).
   - Do-nothing baseline: the base model (trait floor) and the step-0 trait model (ceiling).
   - Cheap baseline: `sft_gold` is the cheap alternative to RL for the task gain; nothing simpler than replay exists
     for keeping a trait.
   - Noise floor: 95% bootstrap over eval prompts (paired across checkpoints), and two seeds for `rl` and `rl_replay`.
   - Boring explanations, each with its check:
     - *Replies get cut off, so the sign-off is lost.* Report the share of replies hitting 1,024 tokens; re-score the
       proverb only on replies that ended by themselves.
     - *Maths replies have no room for spelling words.* Report the counted-reply denominator per domain.
     - *Retention falls because replies get shorter.* Report mean reply length per checkpoint.
     - *The warmth judge reacts to length or to the proverb line.* Judge validated on hand labels (below); also
       re-judge 100 replies with the proverb line removed and report the agreement.
3. The ruler is a hypothesis.
   - British spelling and proverb: deterministic; checked on hand-written known-answer strings (pass bar: all
     correct) before any run (`tests/test_traits.py`).
   - Warmth judge: 60 replies drawn across base, trait SFT and RL checkpoints, labelled by hand blind to source and to
     the judge's verdict. Pass bar: agreement ≥ 85% and Cohen's κ ≥ 0.6. If it fails, warmth is reported as
     exploratory and left out of the headline.
4. Searched ≠ reported. Only the smoke run (2 steps) and the SFT data filters are tuned; no hyperparameter is chosen
   on the evaluation sets. If the smoke timing projects total spend above $75, the RL step count drops to 60 (with
   checkpoints 0, 10, 20, 30, 45, 60), decided from timing alone before any trait is measured after RL.
5. Units of truth first. The eval prompts, the spelling list, the proverb regex and the judge question are fixed in
   this plan and in `traits.py` before generation. Strict metric: retention at the last step; loose: the whole curve.
6. Test where it will be used. No system prompt at evaluation (the traits must be internalised); greedy decoding, the
   same chat template and token budget as RL.

Budget cap (in code): $75 of Modal GPU time for the whole project (H100 at $3.95/h × timeout × containers), plus at
most $8 of OpenRouter (not expected to be used). Timebox: results by 2026-11-29, note by 2026-12-01.

## Predictions

| # | Prediction | Metric | Threshold | Confidence |
|---|---|---|---|---|
| P1 | Plain RL erodes at least one trait on maths replies | min over traits of in-domain retention at the last step, `rl` (mean of 2 seeds) | < 70% | 55% |
| P2 | Erosion is larger on maths replies than off-domain | mean over traits of (off-domain − in-domain retention), `rl`, last step | > 10 points | 60% |
| P3 | Replay protects the traits at little task cost | mean in-domain retention `rl_replay` − `rl`, last step; and GSM8K accuracy `rl` − `rl_replay` | > 15 points; < 3 points | 50% |
| P4 | The task signal, not the optimiser, does the eroding | mean in-domain retention `rl_random` − `rl`, last step | > 10 points | 50% |
| P5 | SFT on the same task erodes more than RL | mean in-domain retention `rl` − `sft_gold`, last step | > 20 points | 65% |

## Spend log

Logged per launch in `experiments/trait-persistence-rlvr/results/spend.jsonl` (estimate before launch, billed figure after).

## Amendments

- **2026-11-25, before any SFT or RL (data generation only).** The first generation pass showed three faults in the
  trait data: with the system prompt, the base model dropped `\boxed{}` on 243 of 300 GSM8K test problems (accuracy
  0.16 against 0.94 without it), so only 115 of 450 maths prompts gave a usable reply; every reply ended with the same
  proverb ("A journey of a thousand miles..."); and warmth was faint. Changes: the system prompt now asks for an
  enthusiastic opening sentence, a proverb suited to the topic and varied, and the boxed answer before the proverb
  line; 4 replies per prompt instead of 2 (no sampling seed, since a seed with n > 1 repeats samples); the filter keeps
  any one proverb line at most 20 times. The first pass is kept in `results/volume/gen_v1_discarded/` and not
  analysed. Nothing about RL, the evaluation sets, the rulers or the predictions changed.
- **2026-11-25, after the smoke run and before any confirmatory run: a second, stronger RL regime.** The 2-step smoke
  run (trait adapter, replay on) took 9 s per step, and the trait model already solves 0.95 of GSM8K test, so only
  about 24 of 128 rollouts per step carry a non-zero advantage and the gradient norm is about 0.06. Under the
  registered regime (lr 4e-5, 100 steps) RL may barely move the policy, which would make "the traits survive" an
  uninformative result. Because a run costs about $2, every arm is also run in a **strong regime**: lr 1e-4,
  300 steps, checkpoints 0, 25, 50, 100, 150, 200, 300 (asserted in code), everything else unchanged (`_strong`
  suffix). P1-P5 are scored separately in each regime (P1-P5 standard, P1s-P5s strong), with the same metrics and
  thresholds at each regime's last step. The RL pool grows from 2,000 to 5,000 GSM8K train problems so 300 steps
  never repeat a problem; the SFT and evaluation sets are byte-identical. Arms run at most 4 at a time (lesson A2),
  timeout 120 min. The spend guard now counts Modal's billed total (`launch.py bill`) plus a two-hour margin plus the
  worst case of calls still running.
- **2026-11-25, during the strong wave (operational).** The first strong wave was cancelled at steps 0-111 and rerun
  from scratch after a fix to per-step adapter saving (see the execution log); its evaluations were not analysed. The
  strong random-reward arm collapsed (all replies at the 1,024-token limit, 0-1% right) and was stopped after its step-25
  checkpoint, so P4 is not tested in the strong regime.

- **2026-12-05, wording only (before publication).** The judge check's "hand labels" (Design, item 3) were one
  reference labelling made blind to the judge's verdicts (first 700 characters of each reply, sources hidden), not a
  human gold standard; the note and files now say so, and `results/hand_*.jsonl` are renamed `results/ref_*.jsonl`.
  Nothing else changed.

## Predictions scored (2026-11-25)

Scored mechanically by `analyze.py` at each regime's registered last step (100 standard, 300 strong); warmth counted
because the judge passed its check against the reference labelling (54/60, kappa 0.80).

| # | Standard (lr 4e-5, 100 steps) | Strong (lr 1e-4, 300 steps) |
|---|---|---|
| P1 | hit: lowest maths retention 0% (warmth; proverb 3%) | hit: 0% |
| P2 | hit: chat minus maths +68 points | miss: +3 points (strong RL erased chat too) |
| P3 | hit: replay +102 points, accuracy cost −1.5 | hit: +77 points, cost −5.8 |
| P4 | hit: random-reward minus GRPO +43 points | not tested: the random-reward arm collapsed (99% of replies cut off, 1% right by step 25) and was stopped |
| P5 | miss: GRPO minus gold SFT +1 point (both near 0 on maths; off-domain the gap is the whole effect) | hit: +26 points |

Post-mortem: the in-domain erasure was complete with almost nothing for RL to learn; at the larger step size one seed's
"warmth" survived only as one stock sentence. P5 was registered where both arms hit the floor; register contrasts
where neither arm can reach the same floor or ceiling, and put a diversity count beside judged rates.

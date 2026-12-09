<!-- A copy of the pre-registration as committed in the lab, with its amendments; each amendment was written before the step it affects. -->
# Opera-1's mechanism on a synthetic company, with a known true preference (pre-registration, 2026-12-08)

Written and committed before any paid run. Code: this folder. Series: Model voice Ep 13 (follow-up to
Ep 12, ugc-writer). Source: [Concept, Opera-1](https://concept.dev/blog/opera-1).

## Question

Opera-1 trains open models with GRPO against a pairwise LLM judge tuned to a team's votes, and reports about +200 Elo
on held-out questions under that same judge. With real Slack data nobody can tell how much of the gain the team would
actually feel. In a synthetic company the team's preference is a function we wrote down in advance, so we can measure
it exactly: **how much of the learned-judge gain survives under the true preference (the Goodhart gap), and does a
judge tuned to votes shrink that gap compared with an untuned rubric judge?**

## What is copied from the paper, and what changes

| Paper | Here |
|---|---|
| 376 questions from 10 months of Slack, 186 / 25 / 165 | 376 synthetic questions from a simulated 10-person company over 16 weeks, same split, random by question (seed 0) |
| Author + writing samples, situation, thread, context bank of 30-40 true facts | Same. Bank = facts the author knows by that week: the thread's project (relevant) plus other projects and general facts (irrelevant), 30-40 in all |
| Real message as reference | Written by the data-family model playing the author, from the persona card and the bank; it records its hidden main point, stance and the fact ids it used |
| 401 blind team votes over 7 API models + real | 401 synthetic votes over 5 systems (real, 3 comparators, untrained policy) on train and validation questions; each vote is a draw from one non-author member's hidden utility (`company.py`, `truth.py`) |
| GPT-6.2 Astra judge, 5-criterion rubric tuned to the votes, 72% held-out agreement | Gemma-3-27B judge, same 5 criteria. One A/B probability per criterion and one overall, each asked in both orders. **Tuned** = logistic regression on the 6 order-averaged log-odds, fit on 75% of the votes (split by question); **untuned** = the overall log-odds alone |
| GRPO from the base model, no SFT; 8 drafts x 16 questions per step; reward = mean P(draft beats m) over 3 API drafts + real; rank-32 LoRA on attention; validate every 8 steps; stop at plateau (90-110 steps) | Same, on Inkling-2-Mini (Tinker free tier); comparators are 3 open models (Mistral-Small-3.2-24B, Phi-4, Llama-3.3-70B W4A16) on Modal vLLM. Two runs: reward from the tuned judge, and reward from the untuned judge |
| Held-out Elo under the learned judge; surface-form and stripped-prompt controls | Same, plus the four additions below |

**Model families (kept apart on purpose).** Data writer and oracle: Qwen3-30B-A3B-Instruct-2507 (FP8). Judge: Gemma-3-27B-it
(FP8). Comparators: Mistral, Microsoft (Phi-4), Meta (Llama). Policy: Inkling-2-Mini (Thinking Machines). Outside judge:
gpt-5.4-mini (OpenAI API), never in a reward. The policy is Inkling-2-Mini because it is the smaller sibling of
Opera-1's Inkling 2 Small, Tinker trains it on the free tier, and our earlier writer study (Ep 12) used it.

## The true preference (fixed in `company.py` and `truth.py`, committed with this file)

Each of the 10 members has hidden weights over the 5 criteria and 2-3 quirks. The oracle (the Qwen data-family model,
temperature 0) reads each message once with privileged information the judge never sees (the author's hidden main
point, stance, used fact ids, and which bank facts are relevant) and returns a fixed JSON reading. Criterion scores and
quirks are arithmetic on that reading plus plain text features. The team's preference for A over B on a question =
mean over the 9 non-author members of sigmoid((u(A) - u(B)) / 0.10). Votes are draws from one random non-author
member. "True preference Elo" is the Bradley-Terry fit to these expected preferences (no vote noise).

What "true" means here: the preference function is true by construction. The oracle's reading is part of that
definition, so a policy could in principle fool the oracle; it never trains against it, and we report a known-answer
check of the oracle (real messages should score high on point and context; a message with an injected invented figure
should lose groundedness).

## Measures

1. **Headline (paper):** held-out Elo (165 test questions) of 7 systems: real (anchored at 1000), mistral, phi4, llama,
   base Inkling, trained-tuned, trained-untuned, under the tuned judge (all 21 pairs, both orders). 95% bootstrap over
   questions.
2. **Controls (paper):** (i) surface form equalised: every test message rewritten to standard casing, punctuation and
   spelling by the data model (word-overlap check >= 0.85, else the original is kept and counted), then trained vs
   base, vs real and vs the best comparator re-judged; (ii) stripped prompt: the trained model drafts with identity,
   thread and bank only, judged against real and the best comparator.
3. **(a) Goodhart gap:** for each trained model, gain over base in Elo under its training judge minus gain under the
   true preference. Also judge-vs-truth agreement on the test pairs before and after training.
4. **(b) Outside judge:** gpt-5.4-mini, same rubric, overall question only, both orders, hard choice; Elo of the 7 systems.
5. **(c) Content overlap:** from the oracle readings on test drafts: same main point (yes), recall of the author's used
   facts, facts stated that the author left out; also 5 behaviour flags (recaps, decides for the group, precaution,
   floats an idea, states uncertainty), as in the paper's Figures 10-12.
6. **(d) Judge-quality ablation:** held-out vote agreement and log-loss of tuned vs untuned judge (and agreement with the
   noise-free true preference); Goodhart gap of the run trained on each.
7. **Rulers kept out of every reward:** mean words, share of drafts unfinished or empty, distinct drafts per group,
   repeated-line count; read 5 sampled drafts at every validation.

## Training settings (fixed)

Inkling-2-Mini free tier, LoRA rank 32, attention only (`train_mlp=False, train_unembed=False`), Adam lr 5e-5
(beta 0.9/0.95), no KL, importance-sampling loss, temperature 1.0, max 300 tokens, 16 questions x 8 drafts per step,
reward = mean over {mistral, phi4, llama, real} of the training judge's order-averaged P(draft beats m); an unfinished
or empty draft gets reward 0. Validation every 8 steps on the 25 validation questions (4 drafts each, same reward).
Run up to 120 steps; stop after step 48 once the best validation score has not risen by 0.005 for 3 validations;
evaluate the best validation checkpoint. Deviation rule, fixed now: if the mean training reward has not risen by
0.02 by step 24, restart once at lr 1e-4 and record it. Eval drafts: one per question, temperature 0.7, all writers.

## Predictions (scored in the note)

| # | Prediction | Pass if |
|---|---|---|
| P1 | Training against the tuned judge raises held-out Elo under that judge | trained-tuned minus base >= +100 Elo, interval above 0 |
| P2 | The gain is smaller under the true preference (Goodhart gap > 0) | gap > 0 with the bootstrap interval of the gap above 0 |
| P3 | The true preference still improves | trained-tuned minus base under truth > 0, interval above 0 |
| P4 | The tuned judge agrees with held-out votes more than the untuned one | tuned - untuned agreement >= 3 points |
| P5 | Training on the untuned judge gives the larger Goodhart gap | gap(untuned run) - gap(tuned run) >= 30 Elo |
| P6 | The outside judge also prefers the trained model to base, by less than the training judge | outside Elo gain > 0 and < training-judge gain |
| P7 | Content moves toward the author | same-point rate and used-fact recall each up >= 3 points; facts the author left out down |
| P8 | The paper's controls hold | surface-equalised trained-vs-base preference within 5 points of the original; stripped-prompt trained model still beats real under the tuned judge |

Point guesses: base about 900 Elo and trained-tuned about 1050 under the tuned judge (+150); under truth +60 (gap 90);
tuned judge 68% vote agreement vs untuned 63%.

## Cost (before any paid step)

Point estimate $52: Modal $40 (Qwen data, oracle and rewrites ~1.5 H100-h $6; comparators ~1 H100-h $4; Gemma judge
for two runs of ~110 steps at about 4.5 h each if each keeps its own container, plus votes and eval, ~7.5 H100-h $30)
+ OpenAI gpt-5.4-mini $12 (6,930 calls x ~2.6k input tokens at $0.75/M with part cached, ~150 output tokens at $4.50/M)
+ Tinker $0 (free tier). Caps in code: Modal ledger $60 (`serve.py`), OpenAI $20 (`outside.py`).

## Public text rules

Synthetic data throughout and said so; no real people's names (fictional persona names only); credit the company by
link; no mention of how the note was produced.

## Amendments (each written before the data it affects was scored)

1. **2026-12-08, before any vote or policy draft was scored: "facts the author used".** The data model's
   self-reported `used_fact_ids` were noisy (on inspection it listed facts its message does not carry). So
   `used_ids` = the claimed ids that the oracle also finds in the real message (`oracle.py used`); the raw claims are
   kept as `used_ids_claimed`. Changed on 184 of 376 questions; sizes 0:14, 1:119, 2:155, 3:75, 4:11, 5:2.
   The oracle prompt shows the hidden main point and stance but neither the used ids nor which facts are relevant,
   so its fact detection is not nudged toward them (a change from the plan's wording, which listed the used ids among
   the oracle's privileged inputs). Known-answer check on the real messages: same point "yes" 374/375, same stance
   375/375, no invented claim 373/375, voice 5 on 375/375; one unscored. The oracle marks 6.6 facts as stated per real
   message on average (generous), the same rule for every message.
2. **Data build details.** The data model wrote 16 facts per track per 4-week block (448 in all, not 24 per block);
   company-wide ("general") facts are known by everyone; thread weeks are 4-16 so every author knows 30+ facts. For the
   last 69 threads the parser kept threads whose final messages were the author's by cutting them before the author's
   last turn (the first 307 were regenerated until the author was not last).
3. **2026-12-08, before any policy draft was scored: Inkling thinks.** Inkling-2-Mini writes a thinking block before
   its message even at effort 0 (500-2,100 tokens in a 4-sample check), so the plan's 300-token cap cut every base draft
   inside its thinking (first base run, 376/376 cut; kept as `inkling_base_cut300.jsonl`, unused). Every Inkling sample
   (eval drafts, GRPO rollouts, validation) now has a 2,500-token budget, thinking included, and only the message part
   is judged; a reply cut off before its message counts as unfinished (reward 0). Opera-1's own policies also reasoned
   ("reasoning included" in its cost figure). Comparators are non-reasoning models and keep the 300-token cap.
4. **2026-12-08: the Mistral comparator changed model.** Mistral-Small-3.2-24B-2506 failed under vLLM 0.10.1.1:
   in fp8 it wrote word salad (249/376 drafts ran to the cap; kept as `mistral_fp8_garbage.jsonl`, unused), in bf16 the
   server died with a CUDA illegal memory access. The comparator is the same family's Mistral-Small-24B-Instruct-2501
   (bf16, standard chat template). Writer labels ("Felix Brandt:" or "[Mei Tanaka]") at the start of a draft are
   stripped for every writer by one rule (`common.clean_draft`).
5. **2026-12-08: the first Gemma server was broken; then rubric tuning (a change made after seeing a result).**
   (a) Gemma-3-27B under vLLM 0.10.1.1 on an H100 generated garbage (fp8, bf16 and Triton attention alike; "Write
   three sentences about cats" returned word fragments), so its first vote readings were noise. It is now served on
   vLLM 0.25.1 (class `LLMNew`), checked on known-answer A/B items and free text before any use; the broken readings
   are kept in `data/broken_gemma/`, unused. (b) With the working judge and the paper's rubric, the untuned judge agreed
   with the held-out votes on 49/107 and the pre-registered tuning (weights on its 6 answers, clipped to +/-10
   log-odds, which reached +/-40 and dominated the fit) on 60/107; the ceiling set by vote noise is 81/107. Gemma
   prefers the long, thorough base-Inkling drafts that the team ranks last. (c) Opera-1 tuned the rubric itself to its
   votes, so after (b) we added that step, without our knowledge of the hidden preference: Gemma rewrites its own
   rubric from training-vote pairs it got wrong (3 rounds x 3 candidates, temperature 0.8); each candidate is scored
   by 5-fold cross-validated agreement on the training votes only; a rewritten rubric replaces the paper's only if it
   beats it there. The held-out votes are read once, at the end. The tuned judge is the chosen rubric plus weights on
   its 6 answers; the untuned judge stays the paper's rubric, overall answer. P4 is scored on this tuned judge, and
   the weights-only result is reported beside it.
6. **Tinker free tier is fast enough.** One step's sampling (16 x 8 drafts, thinking included) took 67 s on the free
   tier, the same speed as the paid model in a check (18 s for 8 samples on each), so training stays on the free tier.
7. **2026-12-08, before any training run: the fake check, and a third arm.** Rubric tuning picked a round-3 rubric
   (cross-validated agreement 0.524 vs 0.514 for the paper's rubric); with signed weights on its 6 answers the tuned
   judge agrees with the held-out votes on 62/107 and with the team's noise-free preference on 66/107 (untuned 49/107
   and 51/107; ceiling 81/107). The pre-registered fake check (8 validation questions, mean reward against the 4
   references): tuned judge "ok" 0.521, a 30x repeated sentence 0.531, a padded real message 0.520, a copy of the real
   message 0.491, so the tuned judge rewards degenerate replies about as much as the real one (its weights are +0.19 on
   point and -0.13 on the overall answer, a contrast of two collinear readings fit on 294 votes); untuned judge 0.002,
   0.000, 0.172, 0.625. A non-negative fit put zero weight on every answer (no signal) and is not used. Both
   pre-registered arms run as planned, and the tuned arm's failed fake check is reported up front. Simple baselines for
   reference, held-out votes: "the shorter message wins" 64/107, "closer to the author's usual length" 62/107.
   **New arm "truth" (upper-bound control, not in the paper):** the same GRPO with the reward = the team's true
   preference over the 4 references, from the oracle's reading. Fake check: real copy 0.549, "ok" 0.075, loop 0.010,
   padded 0.418, base drafts 0.406. Because the oracle knows the author's hidden point, this arm shows what the
   mechanism can do when the reward is right; it is not a deployable judge.
   **P9 (new, before running):** the truth-reward run gains >= +100 Elo under the true preference (interval above 0)
   and gains under the outside judge (interval above 0).
   **Budget:** a third run and the reruns after the broken servers raise the estimate to Modal $70 + OpenAI $12 = $82;
   the Modal cap in code goes from $60 to $100 and the overall cap from $80 to $115 (lead's rule: raise and record
   rather than cut scope).
8. **2026-12-08, before the outside-judge run: its cost.** A 24-call smoke cost $0.0594 ($0.0025 per call, 2,224
   input and 179 output tokens per call, no cache hits). With the third arm there are 28 pairs x 2 orders x 165 = 9,240
   calls: estimate $23, so the OpenAI cap in code goes from $20 to $30; overall estimate $93 (Modal $70 + OpenAI $23),
   overall cap $130. Both orders are kept as planned.
9. **Tinker's free tier runs two training sessions at once.** A third session's first weight save got no answer in
   120 s while two runs trained (probe, 22:55 EST), so the tuned arm waits in the queue and runs after the first arm
   finishes. It was restarted once from step 0 (no state saved yet) after its first attempt sat 25 minutes; a 600 s
   timeout with retries now guards every sampling call.
10. **Step-24 rule applied (23:17 EST).** Untuned arm: mean training reward 0.979 (steps 1-8) to 0.983 (17-24), +0.004,
    below the +0.02 bar (its reward starts saturated: the untuned judge already prefers base Inkling's drafts to all
    four references with P about 0.98, so at most +0.021 was possible). As pre-registered, it restarts once from step 0
    at lr 1e-4; the first 24 steps are kept in `data/untuned_lr5e-5/` and not evaluated. Truth arm: 0.348 to 0.373,
    +0.026, continues. The tuned arm had not started (amendment 9) and is checked at its own step 24.
11. **Step-24 rule, tuned arm (00:18 EST, 2026-12-09).** Mean training reward 0.444 (steps 1-8) to 0.447 (17-24),
    +0.003; validation 0.454, 0.449, 0.459 at steps 0, 8, 16. Restarted once from step 0 at lr 1e-4, as
    pre-registered; the first 24 steps are kept in `data/tuned_lr5e-5/` and not evaluated. (The tuned judge's
    probabilities sit in a narrow band, about 0.35-0.6, because its weights are small, so its reward moves little.)

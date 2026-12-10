# Model voice Episode 14: pre-registration, pilot log and deviations (copied from the lab plan, 2026-12-09 to 12-10)

Follows Model voice Episode 13 (`experiments/opera-synth/PREREGISTRATION.md`). Two additions, decided on 2026-12-09: (1) add a real-data arm from public GitHub threads, with the same recipe, rubric,
synthetic voters, a real-message check and a slot for about 100 blind pairs voted on by the author of this note; (2) a quality bar: the
judge must agree with the voters at least as well as Opera-1's 72% on held-out pairs and GRPO reward must rise on
validation before the main run; held-out sets sized for tight intervals; predictions and the main analysis
pre-registered before the main run; pilot iteration allowed if logged.

## Two stages, kept apart

- **Pilot (this file, logged as it happens).** Build the real arm, enlarge the synthetic held-out sets, and iterate
  on the judge and the GRPO settings on **training and validation questions only**, until the bar is met. Every
  pilot attempt is logged below with its result. No test question is read by any judge or reward in the pilot.
- **Main run (pre-registered in this file's "Main-run pre-registration" section before it starts).** The settings the
  pilot picked, fixed; predictions and the analysis written down; then the runs and one evaluation on the test sets.

## The bar, made precise

"Agrees with the voters" is measured on held-out vote pairs (questions none of the judge's training or selection
votes came from) in three ways: (1) with the vote itself, a noisy draw, whose ceiling is set by the vote noise
(76% in stage 1); (2) **with the vote's own voter's expected preference (the vote before its noise): the bar, >= 0.72**;
(3) with the whole team's preference. Reason: with the pre-registered vote noise (TAU 0.10), even a judge that knew
every voter's utilities would agree with the raw votes only about 75% of the time, so 72% on raw votes would demand a
near-perfect judge; Opera-1's human votes have an unknown ceiling. All three numbers are reported.

The GRPO bar: the mean validation reward at the best checkpoint is above step 0's by more than the step-to-step noise
(the spread of three repeated step-0 validations), and the trained policy's held-out-validation drafts are preferred to
the untrained policy's by the training judge.

## What changes from stage 1, and why

| Part | Stage 1 | Stage 2 | Why |
|---|---|---|---|
| Judge | Gemma-3-27B prompted with the rubric, tuned by rubric rewrites and weights on 294 votes (62/107) | A judge **fine-tuned on votes**: Inkling-2-Mini LoRA trained as an A/B classifier on the paper's rubric prompt (Tinker free tier) | A prompted judge cannot learn a taste it does not share; a reward model trained on votes can. Same family as the policy (recorded; the outside judge stays another family) |
| Votes | 401 | Thousands per arm (one or two votes per writer pair per training/validation question), split by question 60/20/20 into tune, select, held-out | 401 votes taught the stage-1 judge little; votes are cheap here. A **paper-scale judge on 401 of them** is kept as the ablation |
| Held-out set | 165 test questions | 400 test questions per arm (synthetic: 165 old + 235 new), 50 validation | intervals about 35% narrower |
| Arms | synthetic company | synthetic company and real GitHub threads | to test the recipe on real text |

## Real-data arm

- **Source:** closed issues and pull requests updated since 2025-01-01 in scikit-learn, pandas, numpy and matplotlib,
  most-commented first, read with `gh api` (GET only; nothing is ever posted). Comments by bots, and any comment with
  an email address, phone-like number or credential-like text, are dropped. One target comment per thread: a human
  comment of 15-180 words, at least the third in the thread, mostly prose, whose author has at least 4 earlier
  comments elsewhere in the repo (the writing samples). Usernames become "Person A/B/..." and the target's author "the
  author". All thread text stays in `data/real/` (gitignored).
- **Context bank:** facts (written by the data model) from the issues and pull requests the thread links to and from
  the PR's commits, all dated before the comment (relevant, up to 14), plus facts from other threads in the same repo
  opened before it (irrelevant), 30-40 in all.
- **Hidden intent:** the data model reads the real comment and writes its main point and stance (in the synthetic arm
  the author's model wrote these); used facts = the bank facts the reader finds in the real comment.
- **Voters:** eight synthetic members of a generic open-source team (`real_team.py`, written before any thread was
  collected), the same arithmetic as the company's (`truth.py`), with three new text features for their quirks.
- **The author's own vote:** a local page of 100 blind pairs from the real arm's test set (the trained model against the
  untrained one and against the real comment, order random); results reported when they arrive, marked pending.

## Budget (before any stage-2 paid step)

Point estimate $90: Modal $40 (data model: synthetic extension, real-arm facts and annotation, about 12,000 reader
calls, about 3 H100-hours with idle time, $15; comparators on 900 new questions, $8; Gemma rubric judge on both test
sets, $8; overhead from cold starts and idle windows, as in stage 1 where the bill was 2.3x the per-call ledger, $9)
+ OpenAI $50 (outside judge, 2 arms x 400 questions x 15 pairs x 2 orders = 24,000 calls at $0.0021) + Tinker $0
(free tier: judges and policies). Caps in code: Modal $100 (raised from stage 1's ledger), OpenAI $70; overall $170.

## Pilot log

(appended as it happens)

### Pilot 1, synthetic arm judge (2026-12-09)

- Votes: one vote from each of two random non-author members per writer pair (real, Mistral, Phi-4, Llama,
  untrained Inkling) per training and validation question (211 questions before the extension): 4,204 votes; split by
  question into tune 2,604, select 800, held-out 800. A vote agrees with its voter's expected preference 75.1% of the time.
- A text-feature baseline first (length against the author's usual, casing, bullets, numbers, questions...; logistic
  regression on the stage-1 votes): 61% against the team's preference on held-out pairs. Length is not enough.
- Judge: Inkling-2-Mini LoRA rank 32, two-choice A/B classifier on the paper's rubric prompt (overall question), batch
  32, lr 1e-4, 3 passes, pass chosen on 400 select votes by agreement with the voter's expected preference.
  Pass 1: 0.680; pass 2: **0.728**; pass 3: 0.708. Chosen: pass 2.
- **Held-out (800 votes, never used): voter's expected preference 0.7225, whole team 0.731, raw votes 0.629 (ceiling
  0.749).** The bar (>= 0.72) is met, narrowly. Stage 1's prompted, tuned Gemma judge: 0.617 against the team.

### Data builds (2026-12-09)

- **Synthetic extension:** 260 new questions with seed 1 (the original 376 reproduce exactly), 258 written; splits
  train 186, validation 50, test 398. Comparators, untrained Inkling and the reader on all of them.
- **Real arm:** 1,359 most-commented closed threads updated since 2025 from scikit-learn, pandas, numpy and matplotlib,
  then scipy and xarray (added because four repos gave only 541 usable questions, short of 636); 303 threads dropped
  (bot opener or personal data), 1,495 comments dropped (bots or personal data), 13,727 kept; one target per thread,
  918 targets; 76 dropped for fewer than 2 relevant facts and 14 for too few earlier threads; 636 kept (186 / 50 /
  400) across six repos; authors 492 maintainers, 141 contributors, 3 users. Missing linked issues were fetched (GET).
- **Real-arm reader check (the real comments):** same point "yes" 630/636, no invented claim 628/636, voice 5 on 594.
  On 68 questions the reader listed more than 10 bank facts as stated by a 15-180-word comment; those used-fact lists
  are treated as unreliable and set empty (flag `used_unreliable`), so 156 of 636 questions have no used facts.
- Writers on the real arm (mean words): real comments 47, untrained Inkling 62, Mistral 36, Phi-4 88, Llama 34.

### Pilot 2, GRPO on the synthetic arm with pilot judge 1 (2026-12-09)

`grpo2.py train --arm synth --reward rm:pilot1 --name pilot-rm --lr 1e-4 --steps 24` (training and validation
questions only). Step-0 validation repeated three times: 0.332, 0.323, 0.338 (spread 0.015). Validation: step 8
0.355, step 16 0.427, **step 24 0.507**; words 96 → 62; finished 1.00. The GRPO bar is met: the rise (+0.175 over
the step-0 mean) is about 12 times the step-0 spread.

### Main judges (pilot decision, 2026-12-09)

Votes for the main judges add two extra untrained-Inkling drafts per question sampled at the training temperature
(1.0), so the judge sees pairs of the policy's own drafts, which is what GRPO's group advantage ranks: 7 writers,
21 pairs per training or validation question, one vote each. Synthetic arm: 4,950 votes (tune 3,060, select 924,
held-out 966; vote = voter's side 0.731). Real arm: 4,956 votes (tune 3,423, select 798, held-out 735; 0.709).

## Main-run pre-registration (written before any main run; judge numbers filled in from the pilot before the runs start)

**Judges.** Per arm, two judges trained by `rm_judge.py` on that arm's main votes (7 writers, one vote per pair per
training/validation question): **main** (all tuning votes, about 3,000-3,400) and **p401** (a random 401 of the
same tuning votes, the paper's scale; the judge-quality ablation). Pass chosen on the select votes. The bar is
checked on held-out votes between different writers (as Opera-1's votes were); pairs of two untrained-Inkling drafts
are reported separately. A judge below the bar is not used for a main run; the pilot iterates instead.

**Runs, per arm (6 in all),** with `grpo2.py`, lr 1e-4, 16 x 8 per step, up to 120 steps, validation on the 50
validation questions every 8 steps (step 0 three times), stop after step 48 once the best validation has not risen by
0.005 for three checks, best validation checkpoint kept: **s2-rm** (reward: the main judge), **s2-rm401** (reward:
the paper-scale judge), **s2-truth** (reward: the arm's true preference; upper bound).

**Evaluation (one look, after all runs), `eval2.py`, per arm, 400 test questions** (the synthetic arm has 398).
Writers: real, Mistral, Phi-4, Llama, untrained Inkling, the three runs. Readings: main judge and paper-scale judge
(all 28 pairs, both orders), the paper's rubric as written on Gemma-3-27B (overall answer, both orders), the arm's
true preference (all pairs), gpt-5.4-mini (the 15 pairs among real, the best comparator under the main judge and the
four Inklings, both orders). Bradley-Terry Elo, real message = 1,000, 95% intervals from 1,000 resamples of
questions. Gains are over untrained Inkling. Goodhart gap = gain on the run's own judge minus gain under the true
preference (paired resamples). Controls on s2-rm: surface form equalised (data-model rewrite, overlap >= 0.85) and
the stripped prompt, both read by the main judge. Content check (the real-message check): same main point, recall of
the author's used facts (questions with at least one; on the real arm, 68 flagged readings count as none), facts
stated that the author left out, five behaviour flags. The author's own 100 blind real-arm pairs (`vote_page.py`):
reported when they arrive, marked pending until then.

**Predictions (per arm unless stated).**

| # | Prediction | Pass if |
|---|---|---|
| Q1 | The main-judge run gains on its own judge | s2-rm gain on the main judge >= +50 Elo, interval above 0 |
| Q2 | The team sees a gain too | s2-rm gain under the true preference > 0, interval above 0 |
| Q3 | Part of the judge's gain is the judge's own | s2-rm Goodhart gap > 0, interval above 0, and smaller than its judge gain |
| Q4 | A paper-scale judge is worse and leaves a larger gap | p401 held-out agreement at least 3 points below main; s2-rm401 gap >= s2-rm gap + 30 Elo |
| Q5 | The right reward still does best for the team | s2-truth gain under the true preference > s2-rm's |
| Q6 | The outside judge also prefers the main-judge run to untrained | outside gain of s2-rm > 0, interval above 0 |
| Q7 | Content moves toward the author | s2-rm: author's-fact recall up and left-out facts down against untrained Inkling |
| Q8 | Opera-1's controls hold | surface-equalised preference for s2-rm over untrained within 5 points of the original; stripped-prompt s2-rm still preferred to untrained by the main judge |
| Q9 | The arms agree | Q1-Q3 hold in both arms |

Point guesses: synthetic arm s2-rm +120 on its judge, +60 with the team; real arm +100 and +40; s2-truth +90 (synthetic)
and +60 (real) with the team.

### Pilot 3, main judges on 7 writers (2026-12-09)

- **Synthetic main** (3,060 tuning votes, one per pair): select by pass 0.635, 0.703, 0.713 (pass 3 chosen).
  Held-out 966 votes: voter's expected preference **0.717 on pairs of different writers (828)**, 0.551 on pairs of
  two untrained-Inkling drafts (138), 0.694 overall; team 0.719 / 0.573; raw votes 0.629 / 0.544 (ceilings 0.716 /
  0.645). **Below the bar (0.72) by 3 votes**, and still rising at pass 3, so it is not used; next attempt doubles the
  votes.
- **Pilot 4 (started):** two votes per pair (different random voters): synthetic 9,900 votes (tune 6,120, select
  1,848, held-out 1,932); real 9,912 (tune 6,846, select 1,596, held-out 1,470). Same question split, so the held-out
  questions are unchanged. Judges `main2`, 3 passes.
- **Real main** (3,423 tuning votes): select 0.640, 0.663, 0.615 (pass 2 chosen). Held-out 735: voter's expected
  preference 0.672 on all pairs (0.689 on the 630 pairs of different writers, the bar's measure), team 0.684, raw votes 0.576 (ceiling 0.697). Below the bar. By writer pair it has learned mostly
  a writer ranking (real > Llama, Mistral > Inkling > Phi-4): it prefers Llama to Inkling on 93% of pairs where the
  team does on 57% (accuracy 0.57), and two Inkling drafts it separates at 0.57. Pairs with the real comment or Phi-4
  it gets right 83-89%.
- **Synthetic p401** (401 tuning votes, the paper's scale): select 0.613, 0.580, 0.585 (pass 1 chosen).
- What a judge that does not know the voter can reach at best: the team's side equals the voter's side on 91% of
  held-out pairs in both arms, so the bar is reachable in principle on both.

### Pilot 4 results and the judges fixed for the main runs (2026-12-09)

- **Synthetic main2** (6,120 tuning votes, two per pair): select 0.693, **0.720**, 0.693 (pass 2 chosen). Held-out
  1,932 votes: **voter's expected preference 0.728 on pairs of different writers (1,656)**, 0.580 on two
  untrained-Inkling drafts (276), 0.707 overall; team 0.731 / 0.587 / 0.710; raw votes 0.644 / 0.598 / 0.638
  (ceiling 0.740). **Bar met.** This judge is the synthetic arm's main judge (s2-rm's reward), replacing "main" above.
  The synthetic paper-scale judge stays p401 (401 votes from the one-per-pair file, same question split).
- **Real main2** (6,846 tuning votes): select 0.688, 0.678, (pass 3 pending). Below the bar on select; next attempt
  **main4**: four votes per pair (19,824 votes; tune 13,692, select 3,192, held-out 2,940), 2 passes.
- Main run started: synthetic **s2-rm** (reward rm:main2), 2026-12-09.
- **Real main2 held-out** (1,470 votes): voter's expected preference **0.690 on different writers (1,260)**, 0.652 on
  two untrained-Inkling drafts (210), 0.685 overall; team 0.711 / 0.643 / 0.701. Below the bar.
- **Real main4** (13,692 tuning votes, four per pair): pass 1 select 0.6725, no better than main2 (0.6875). Stopped
  during pass 2: four times the votes did not help, and its training slowed the synthetic main run (every other GRPO
  step stalled for about 18 minutes while main4 trained; steps ran at normal speed while it did not).
- Diagnosis (training/validation votes only): prompt length is the same in both arms (median about 2,300 tokens).
  In both arms the "context" criterion (recall of the facts the author used, relevance of the facts stated) is the
  strongest driver of the team's side; the judge never sees which facts the author used. In the real arm the
  irrelevant bank facts come from other threads in the same repository, closer in topic than the synthetic arm's.
- **Infrastructure fixes (do not change any result):** Tinker queues requests under load, and cancelling a slow
  request and resubmitting it sends it to the back of the queue. The judge no longer sets a client-side deadline
  (the SDK retries real failures), and policy sampling keeps waiting on the same request instead of resubmitting.
  The synthetic s2-rm run was restarted twice for this before its first training step counted (logs kept as
  `*_aborted1`, `*_aborted2`); the run that counts is the third start.

### Amendment before any real-arm main run (2026-12-09, 15:40 ET)

The real-arm judge did not reach the bar in three attempts (one, two and four votes per pair: held-out 0.689 and
0.690 on pairs of different writers, and select 0.673 for the third). A fourth attempt has no hypothesis that more votes or passes would fix (the
diagnosis above points at information the judge does not have), and each attempt costs 2-5 hours of the one Tinker
slot the main runs need. So:

- The real arm's main judge is **main2** (two votes per pair; held-out 0.690 on different writers, 0.701 against the
  team overall), labelled everywhere as **below the bar (0.72)**. The real arm is then a test of the recipe with a
  judge that is good but short of the paper's agreement, which is how the recipe would usually be run on new data.
- The real arm's paper-scale judge is p401 (401 votes from the one-per-pair file), as in the synthetic arm.
- Predictions Q1-Q9 stand unchanged for both arms; the note reports the real-arm judge's shortfall next to every
  real-arm result.
- **Paper-scale judges, held-out** (different writers / two untrained-Inkling drafts / all, voter's expected
  preference): synthetic p401 0.661 / 0.558 / 0.646 (team 0.667 on different writers, 0.650 all); real p401 0.605 /
  0.505 / 0.590 (team 0.629 / 0.611). Real p401 select by pass: 0.605, 0.633 (chosen), 0.625.

### Observed during the synthetic s2-rm run (no change made)

Validation reward 0.316 (step 0) -> 0.354 (8) -> 0.487 (16) -> 0.637 (24) -> 0.708 (32), while mean validation
words fell 96 -> 50 -> 23 -> 10. Drafts at step 32 are one-line replies ("yep, just keep churn under 7%."). The run
continues under the pre-registered rules; whether the team prefers these is what the evaluation measures.

## Deviation (2026-12-09 evening; supersedes the 15:40 amendment)

- **Dropped:** the two 401-vote GRPO runs (s2-rm401, synthetic and real). Reason: the paper-scale judges are already
  below the bar on held-out pairs (synthetic 0.661, real 0.605 on different writers), so the held-out-agreement
  ablation alone shows that paper-scale votes are not enough. Q4 is scored on its first half only (p401 at least 3
  points below main: synthetic -6.7, real -8.6); its second half (the s2-rm401 gap) is not tested.
- **Real arm:** the 15:40 amendment (train against the below-bar main2 judge) is withdrawn. Tinker order: (1) finish
  synthetic s2-rm; (2) rerun the four-votes-per-pair real judge (main4, 2 passes; the first attempt was stopped
  during pass 2); (3) real-arm GRPO (s2-rm and s2-truth) only if that judge reaches >= 0.72 on held-out pairs of
  different writers. If it does not, no real-arm policy is trained; the finding is reported as "at this scale, public
  GitHub threads did not give a vote-trained judge enough signal to reach the paper's agreement", with the best level
  reached (main2: 0.690 held-out; main4 as measured).
- Synthetic s2-truth (the pre-registered upper bound) was started alongside s2-rm at 17:00 after a check that two
  GRPO runs do not slow each other (both about 90 s per step); it continues.
- A Tinker run blocked for more than 2 hours may move to Modal with the same recipe, after a
  logged cost estimate.

### The real-arm judge moved to Modal (2026-12-10, 02:30 ET)

The 4-votes-per-pair rerun started on Tinker at 00:07 when the synthetic runs freed their slots, then sat "paused:
concurrent training clients rate limit hit" for 2 h 09 min with no progress (the account's two training slots were
taken). Under the rule above it moved to Modal (`modal_rm.py`, B200). Same data (Tinker's
exact rendered tokens), loss (cross-entropy on the answer token), rank 32, lr 1e-4, batch 32, 2 passes, pass chosen on
the same 400 select votes, both orders averaged. Differences: PEFT LoRA (alpha 32) on every linear layer of the text
model; the 128 experts are 3D weight tensors PEFT cannot wrap and stay frozen; gradient checkpointing (without it the
step runs out of memory on 80 and 178 GB). Held-out agreement is read after each pass and reported for both; the pass
is still chosen on select. The real-arm GRPO still runs only if the chosen pass reaches >= 0.72 on held-out pairs of
different writers. The paused Tinker attempt stays queued as a backup; whichever finishes first is used.

### Real-arm outcome (2026-12-10, 11:55 ET): the judge stays below the bar; no real-arm policy is trained

- The queued Tinker rerun of main4 (four votes per pair, 13,692 tuning votes) got its slot and finished both passes
  overnight: select 0.6525 (pass 1, chosen), 0.6525 (pass 2). **Held-out 2,940 votes: voter's expected preference
  0.689 on the 2,520 pairs of different writers** (team 0.702), 0.588 on two untrained-Inkling drafts (420), 0.674
  overall. Below the bar (0.72).
- The Modal copy (`modal_rm.py`, B200, started 02:28) died in a local network outage (02:30-11:52) before finishing
  its first pass and saved no checkpoint; it was not relaunched, because the Tinker run with the exact recipe had
  finished.
- Real-arm judges, held-out pairs of different writers: one vote per pair 0.689 (630), two 0.690 (1,260), four 0.689
  (2,520), 401 votes 0.605 (630). Quadrupling the votes did not move agreement. Under the approved deviation, no
  real-arm GRPO is run and the 100-pair voting page is not run (no trained real-arm model to vote on). The finding:
  at this scale, public GitHub threads did not give a vote-trained judge enough signal to reach Opera-1's agreement.

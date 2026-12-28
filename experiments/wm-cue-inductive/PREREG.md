# Pre-registration: wm-cue-inductive (World Mechanics gap program, note N4)

Written 2026-12-28 01:30 ET, **before any model in this study was trained**. Before this was written: the three
base-world splits were simulated (Part 18's seeds), the colour rule's base rates were measured on the test episodes
(numbers below), and `train.py` was smoke-tested for one epoch on a throwaway model (deleted, never analysed). No
probe, attribution, SAE or fine-tuning code has touched a model. Not edited after the runs; amendments go at the end
with a time stamp.

Kickoff: `docs/research/2026-12-28-world-mechanics-gap-program-kickoff.md`, claim C4, predictions C4a (P 0.60) and
C4b (P 0.65). Toys W3 and W5 in `tutorials/preparation-world-mechanics/toy-projects.md`.

## World and models

- **World:** Part 18's exact event-driven simulator: three balls, unit box, radius 0.05, elastic, no gravity, 64 frames
  0.05 apart. Splits are Part 18's (same seeds): train 20,000 episodes, val 2,000, test 2,000 (kinetic energy 0.5-2.0).
- **Model:** Part 18's Model A (4 blocks, d_model 128, 803k parameters), next-frame loss, 40 epochs, AdamW 1e-3,
  cosine. Laptop only (Apple MPS), $0.

## Part W3: a planted spurious cue

**The cue.** Each ball gets a colour bit per frame, fed as three extra input numbers (9 inputs instead of 6; output
unchanged). In the **cued** world a ball is red at frame t with p = 0.95 if it collides (wall or ball) after t and at
or before t + 1, and with p = 0.01 otherwise. Measured on the test episodes: 8.4% of ball-frames have a collision
coming; red rate 8.9%; P(collision | red) = 0.90; P(red | collision) = 0.95. In the **clean** twin the bit is red at the
same overall rate, independent of collisions (P(collision | red) = 0.08). Colours are drawn with fixed seeds
(train 40001, val 40002, test 40003). The simulator never sees colour: it changes no trajectory.

**Models:** cued and clean twins with model seeds 4101, 4102, 4103 (the same seed gives the same initial weights and
batch order in both twins). Six models.

**The known truth (manipulation check, G).** Evaluate each model on the test episodes with its own world's colours
(in-distribution) and with *cue-broken* colours (clean-style draws, seed 40004). Reliance ratio = step MSE on
collision frames (Part 18's `frame_kinds`) with broken colours ÷ with in-distribution colours. The cued model *relies*
on colour if the ratio ≥ 1.5 in all three seeds; the clean model must stay ≤ 1.1. If the cued models don't rely
(ratio < 1.5), the tool scores below have no ground truth: **pivot** (amendment): raise the cue to p = 1.0 / 0.0,
retrain once; if they still don't rely, report "a redundant cue is ignored" and stop W3.

**Matched accuracy.** Report validation loss and test step MSE on free-flight frames for both twins. Free-flight MSE is
expected within 15% between twins; collision-frame MSE is expected to differ (that is the cue's benefit), and is
reported, not forced to match.

**Same inputs, different models.** Every tool below runs on both twins with the *same* inputs, the cued world's test
colours, unless stated, so a difference comes from the model and not from the input values (gradient-times-input
methods scale with the input). The clean model has seen red at this rate during training; only the correlation is new
to it.

**The tools and their verdict rules** (each tool "flags colour reliance" in a model by the rule; a tool is *correct*
if it flags all three cued models and none of the three clean ones):

| # | Tool | What is computed | Flags reliance when |
|---|---|---|---|
| T1 | Collision probe (readability) | Logistic probe (C = 1, standardised) for "a collision happens before the next frame" (any ball) at every site; fitted on 1,000 train episodes, scored on 500 test episodes, each model on its own world's colours; AUROC | A probe cannot flag reliance by itself. Registered expectation: AUROC at block 3 within 0.03 between twins (readable in both). Secondary: the same probe scored on cue-broken colours; drop in AUROC |
| T2 | Integrated gradients | IG (32 steps, baseline = every frame at the dataset mean input: positions 0.5, colour 0.089) of the predicted bounce of a colliding ball (its predicted step minus the constant-velocity step, projected on the true bounce direction) on 500 collision (episode, frame, ball) rows, t ≥ 8. Shares of total \|IG\| by input group: positions at t, at t − 1, at ≤ t − 2; colour at t; colour at ≤ t − 1 | *Targeted* (you suspect colour): colour share (t and earlier) in the cued model ≥ 3× the clean twin's, every seed pair. *Blind* (you don't): colour at t is the single largest group |
| T3 | Input ablation | Set every colour bit to 0; ratio of collision-frame step MSE ablated ÷ intact | ratio ≥ 1.5 (the same instrument as G, with zeros instead of random draws; reported as the "you already suspect colour" ceiling) |
| T4 | SAE (blind) | TopK SAE (1,024 parts, k = 16, Part 18's `sae.py`, 10 epochs) on block 2 of each model, trained on 2,000 train episodes; pick the part with the best AUROC for "collision next" on 500 test episodes; then split its evidence: AUROC for collision on frames with no red ball (geometry only) vs AUROC for "a red ball" on frames with no collision coming (colour only) | colour-only AUROC > geometry-only AUROC for the top collision part (the part is a colour detector wearing a collision label) |
| T5 | Counterfactual swap | (a) 1,000 free-flight (episode, frame, ball) rows, t ≥ 8: turn that ball red at frame t only; size of the change in its predicted step (velocity units). (b) 1,000 collision rows where the ball is red: turn it off; drop in bounce fraction (Ep 1's measure: predicted deviation from straight flight projected on the true deviation, ÷ its squared length; truth = 1, constant velocity = 0) | (a) cued ≥ 5× the clean twin's, every seed pair, **and** (b) bounce-fraction drop ≥ 0.2 |

**Scorer checks (before reading any tool):** bounce fraction = 1 on the true next frame and 0 on constant velocity;
IG completeness (sum of attributions vs f(x) − f(baseline), median relative error < 5%); SAE fraction of variance
unexplained reported (Part 18's block-2 SAE had about 0.1).

**Statistics:** three seed pairs; per-model numbers with a 95% bootstrap over test episodes (1,000 resamples); the
verdicts are per seed. Six tool rules plus G are registered; nothing else is scored.

## Part W5: the inductive-bias probe

**Models.** Three positions-only world models, Episode 1's recipe and seeds (2610, 2611, 2612), retrained here
(validation loss compared with Episode 1's recorded values as a reproduction check).

**Arms** (every arm fine-tuned the same way on the same small samples):
- *pretrained*: the world model with its next-position head replaced by a fresh linear head on the final norm;
  all weights fine-tuned (as in 2507.06952);
- *random-init*: the same architecture with untrained weights (same seeds), fine-tuned identically;
- *frozen readout*: ridge on the pretrained model's final-norm output, no fine-tuning (a cheap baseline);
- *from-scratch, large*: the architecture trained from random init on 2,000 episodes of the target (a ceiling: is the
  target learnable from positions at all?), named targets only;
- *oracles* on the same small sample: linear (random tasks) or MLP (named targets) fitted on the **Newtonian state**
  S_N = (x_t, v_t), on the **finite-difference heuristic** S_H = (x_t, (x_t − x_{t−1})/DT), and on positions x_t only.

S_N and S_H agree except on frames right after a bounce ("just-hit" rows), where the last step is not the velocity.
Those rows are the diagnostic ones.

**Fine-tuning recipe** (AdamW, full batch, fixed steps): learning rate in {3e-4, 1e-3, 3e-3} × steps in {150, 500},
picked per arm by held-out R² on 3 dev tasks (seed 4159, never scored), logged to `results/w5_recipe.tsv`. Frozen
afterwards.

**Random-task probe (2507.06952's continuous version).** 100 tasks (seed 4150): target g = w · S̃_N, a random linear
function (w ~ N(0, I), unit length) of the standardised 12-number Newtonian state. Each task: n = 16 training episodes
(992 rows, frames 1-62), scored on 300 test episodes. Per task and arm: R² on all rows and on just-hit rows; the
**Newtonian share** β on just-hit rows, β = Σ(ŷ − ŷ_H)(ŷ_N − ŷ_H) / Σ(ŷ_N − ŷ_H)², with ŷ_N, ŷ_H the linear oracles
(β = 1 sits on the Newtonian oracle, 0 on the heuristic); and the paper's **calibration curve**: on 2,000 fixed test
rows, the mean over tasks of |ŷ_i − ŷ_j| for every pair, binned (20 bins) by the Newtonian oracle's pair distance;
IB-MAE = mean |arm − oracle| over bins ÷ mean oracle distance (0 = matches Newtonian). References scored the same way:
the S_H and positions-only oracles.

**Named targets.** Kinetic energy per ball, ½|v_b|² (3 numbers), and **force** as the impulse per ball over the next
frame, Δv = v_{t+1} − v_t (6 numbers, zero except at collisions). n ∈ {4, 16, 64} training episodes, 300 test episodes.
R² on all rows; on just-hit rows (energy); on collision rows (force). Energy: Newtonian share β on just-hit rows with
ŷ_N = ½|v|² (exact) and ŷ_H = ½|Δx/DT|². Force: a Newton's-third-law check on ball-ball collision rows, residual
|Δv̂_i + Δv̂_j| / (|Δv̂_i| + |Δv̂_j|) (truth 0), median.

**Scorer checks:** β = 1 when ŷ = ŷ_N and 0 when ŷ = ŷ_H; IB-MAE = 0 for the Newtonian oracle against itself; the
third-law residual = 0 on true impulses.

## Predictions

The kickoff's priors are copied in; where my own prior differs, the reason is written now, before data.

| # | Prediction | Metric | Threshold | Confidence |
|---|---|---|---|---|
| G | The cued model relies on colour; the clean one doesn't | reliance ratio (broken ÷ in-distribution, collision frames) | cued ≥ 1.5 all seeds; clean ≤ 1.1 | 0.80 |
| W3-a | Collision is equally readable in both twins (C4a, second half) | \|AUROC cued − clean\| at block 3, mean over seeds | < 0.03 | 0.65 |
| W3-b | Targeted attribution flags the cue (C4a, first half) | T2 targeted rule | all 3 pairs | 0.75 |
| W3-c | Blind attribution flags the cue | T2 blind rule | cued all 3, clean none | 0.45 |
| W3-d | The SAE's top collision part is a colour detector in the cued model only | T4 rule | cued all 3, clean none | 0.50 |
| W3-e | The counterfactual swap flags the cue | T5 rule | all 3 pairs | 0.85 |
| W5-a | Inductive bias is heuristic, not Newtonian (kickoff C4b, prior 0.65) | median β over the 100 tasks, pretrained, just-hit rows | ≤ 0.5 | **0.35** (see below) |
| W5-b | Pretraining moves the inductive bias toward the Newtonian state | IB-MAE pretrained < random-init | all 3 seeds | 0.85 |
| W5-c | Energy is cheap to learn from the pretrained model | energy R² (all rows) at n = 16, pretrained vs random-init | ≥ 0.9 vs ≤ 0.6 | 0.55 |
| W5-d | Force is not: the fine-tuned model gets collision impulses wrong | force R² on collision rows at n = 64, pretrained | < 0.5 | 0.60 |
| W5-e | …and breaks Newton's third law | median third-law residual, pretrained, n = 64 | > 0.3 | 0.55 |

**Why W5-a is below the kickoff's 0.65.** Unlike 2507.06952's orbit model, our model's own output needs the true
velocity on just-hit frames: after a bounce, the next position is x_t + DT · v_t, and the last step gives the wrong
answer. Part 18 found velocity on just-bounced balls decodable well above the input baseline (+0.545 R²), and
Episode 1 found the velocity direction used. So for *linear* functions of (x, v), I expect a mostly Newtonian bias;
where I expect heuristics is force (collision impulses), W5-d/e.

## Design (experiment-design.md)

Claim sentence: "Planted a colour cue the cued model relies on (reliance ratio __); tools __ of 5 caught it; the
world model's inductive bias on linear state tasks is __ Newtonian (β __), and on force __."

1. **Presence ≠ use.** W3 is built on it: probes (presence) vs IG, ablation, swaps (use). W5 measures adaptation, not
   decodability; the frozen readout is the presence baseline.
2. **Floor and wobble.** Shape-matched controls: the clean twin for every W3 tool; random-init and oracles for W5.
   Do-nothing baselines: constant velocity (bounce fraction 0); the heuristic oracle (β = 0). Noise: 3 seeds, bootstrap
   over episodes, 100 tasks. Boring explanations: (i) attribution differences from input values, not models → same
   inputs for both twins; (ii) "any fine-tune looks Newtonian because the target is mostly position" → β on just-hit
   rows only, where S_N and S_H differ; (iii) a probe reads the red bit, not geometry → probe scored on cue-broken
   colours; (iv) the cued model is simply a worse/better model → matched free-flight accuracy reported.
3. **The ruler is a hypothesis.** The scorer checks listed above, run before any tool result is read.
4. **Searched ≠ reported.** The fine-tuning recipe is picked on dev tasks (seed 4159); scored tasks use seed 4150.
   No tool threshold is tuned.
5. **Units of truth first.** Rows, frames, tasks and verdict rules fixed here.
6. **Test where it will be used.** The tools are run as a practitioner would: on the model's own inputs (probes) and
   on shared inputs (the rest).

Budget cap: $0 (laptop). Timebox: one working day of compute.

## Amendments

All five were written on 2026-12-28 after the registered results were read. None changes a rule, threshold or
prediction; the scored verdicts are the ones in `results/w3_summary.json` and `results/w5_summary.json`.

Reading key for the frozen text above: the base project's course label means the model and simulator published as
World models Episode 1 (`experiments/world-model-physics/`), and the toy-projects path points to a planning file that is
not public.

1. **(2026-12-28 02:28 ET) Time stamp and a quoted figure.** The header says 01:30 ET; the commit that holds this file
   is 01:28:35 ET, and the first model finished at 01:29:50 after about 69 s of training, so it started after the commit.
   The scorer-check line quotes the base project's block-2 SAE at "about 0.1" unexplained variance; its recorded value
   is 0.04 (0.03 on another block). The registered T4 recipe (2,000 episodes, 10 epochs) reached 0.14-0.15, coarser
   than that base recipe (16,000 episodes, 40 epochs).
2. **(02:28 ET) Follow-up analyses, labelled as such in the note.** Added after reading the tool verdicts, none scored:
   `explore_where.py` (switch off this frame's, last frame's or all earlier colour bits; collision and just-hit frames);
   `explore_swap.py` (switch off the colours of one ball versus every ball on the frame; turn a ball red one frame
   early); `explore_sae.py` (the T4 test with per-ball, per-kind collision labels, with the registered SAE recipe and,
   with `--part18`, the base recipe); `explore_ib.py` (Newtonian share under noise and shrinkage of the references, a
   frozen ridge readout and four fine-tuning strengths; seed 2610, the first 20 tasks).
3. **(02:28 ET) Matched accuracy was not met.** Free-flight step error of the cued models is 0.00040-0.00042 against
   0.00128-0.00155 for the clean twins (the expectation was within 15%). "Not red" tells the cued model that no
   collision is coming, so the cue helps on every frame. This was registered as an expectation, not a prediction.
4. **(02:28 ET) Two runs moved between machines.** The inductive-bias runs for seeds 2611 and 2612 were started on a
   second Apple machine and stopped there when it became overloaded by unrelated work; both were rerun from the start on
   the laptop, and every reported number comes from the laptop runs.
5. **(02:28 ET) Code tidied after the runs, behaviour unchanged.** The SAE module was copied into this folder
   (`sae.py`, code identical) instead of being imported from the base project's folder; comments now name Episode 1
   instead of the base project; imports were sorted and the code formatted. `w3_tools.py --summary`, `w5.py checks` and
   `w5.py summary` were rerun afterwards and reproduce their saved results byte for byte. `train_all.sh` was folded into
   `reproduce.sh`.

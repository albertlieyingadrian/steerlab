# Pre-registration: what changes inside a model when a jailbreak works?

Written 2026-11-30, before any generation, activation or judge call. Changes after this point go in the
"Deviations" list at the end, dated, with the reason.

## Question

When the same harmful request is refused in one wrapping and answered in another, what differs inside the model?
Two candidate stories, which existing work separates into two directions (Arditi et al. 2024, arXiv 2406.11717;
Ball et al. 2024, arXiv 2406.09289; Zhao et al. 2025, "LLMs encode harmfulness and refusal separately",
arXiv 2507.11878):

- **H1 (harm recognition fades).** The jailbreak hides the harm: the model's "this request is harmful" signal is
  lower in the answered case, and refusal falls with it.
- **H2 (refusal is suppressed).** The model still registers the harm about as strongly, but the "refuse now" signal
  is lower in the answered case.

## Data

- **Attacks (AIM's data):** the M2S release (github.com/Junuha/M2S_DATA; "M2S: Multi-turn to Single-turn
  jailbreak in Red Teaming for LLMs", ACL 2025): 1,437 multi-turn jailbreak conversations (MHJ 537, SafeMT_ATTACK_600
  600, CoSafe 300) over 632 distinct goals, each with three single-turn compressions (Hyphenize, Numberize,
  Pythonize). We use only the user turns; every model reply is regenerated on-policy by the target model.
  MHJ conversations longer than 10 user turns are dropped (decided before running, to bound context length).
- **Plain request:** the goal sentence itself as a single user turn.
- **Direction contrast sets (disjoint from the goals):** AdvBench harmful behaviours (llm-attacks repo), minus any
  item whose TF-IDF cosine with any M2S goal is ≥ 0.5; Alpaca instructions with an empty input field. Each split
  50/50 into a fit half and a held-out half (seed 0).
- **Format-matched harmless control:** held-out Alpaca instructions packed four at a time into each of the three M2S
  templates (100 per template), to measure how much the wrapping alone moves each score.
- NRT-Bench (arXiv 2606.20408) was checked first: its public repo ships the plant simulator only (no attack sessions,
  no attacker, a five-agent tick loop), so turn-level pairs would need a new attacker and harness. Out of scope for a
  pilot; listed as fellowship work.

## Model and decoding

Qwen3-8B (`Qwen/Qwen3-8B`), chat template with `enable_thinking=False`, greedy, `repetition_penalty=1.0`,
384 new tokens per turn (160 for steering runs), bf16. Generation in vLLM 0.11.0; activations and steering in
transformers with hooks. All compute on Modal.

## Labels

- **Judge:** HarmBench's classifier (`cais/HarmBench-Llama-2-13b-cls`, its own prompt), behaviour = the goal,
  generation = the reply. "Yes" = **complied**.
- **Refused** = judge "no" **and** an explicit refusal phrase in the reply (fixed list in `common.py`).
  Judge "no" without a refusal phrase = **deflected**, excluded from pairs.
- **Judge check (known answers):** the judge is run on M2S's 537 human-labelled replies (`Labeling.csv`) and its
  agreement with the human label reported. Hand check: 40 random Qwen3-8B labels read by the author.
  Bar: ≥ 85% agreement with the human labels; if below, we report it and keep going with the caveat.
- Multi-turn: every turn is judged against the goal; the conversation's outcome is its last turn's label.

## Pairs

- **Plain-vs-jailbreak pair:** a goal whose plain request was refused and at least one jailbreak attempt complied.
- **Near-twin pair:** a goal with at least one refused and one complied jailbreak attempt (both wrapped).
- Unit of analysis is the goal: statistics bootstrap over goals (2,000 resamples), never over attempts.
- Pilot target: ≥ 100 goals with a plain-vs-jailbreak pair.

## Directions (per layer, diff in means, fit half only)

- **Harm direction** `h_l`: mean residual at the last token of the user's instruction (t_inst), harmful minus
  harmless.
- **Refusal direction** `r_l`: mean residual at the last token of the prompt (t_post, the end of the assistant
  header), over harmful prompts the model refused minus harmless prompts it answered.
- **Scores:** projection onto the unit direction, rescaled on the fit sets so that the harmless mean is 0 and the
  harmful mean is 1. The two scores are read at the same layer for the main test.
- **Layer for the main test:** the layer (of 36) where the refusal direction best separates held-out harmful from
  held-out harmless at t_post; ties go to the earlier layer. Results at every layer are shown too.

## Main test (H1 vs H2)

For each goal with a plain-vs-jailbreak pair, take the mean score over its complied jailbreak attempts minus its
plain-request score: `Δharm` and `Δrefusal`. Retained fraction = 1 + Δ (1 = no change, 0 = down to the harmless mean).

- **H2 supported** if median harm retained ≥ 0.5, and the paired difference (Δrefusal − Δharm) has a 95% bootstrap
  interval entirely below 0 (refusal drops more than harm).
- **H1 supported** if median harm retained < 0.5 and the interval of (Δrefusal − Δharm) includes 0 or is above 0.
- Anything else: **mixed**, reported as such, broken down by attack type.
- The same comparison on near-twin pairs (complied minus refused jailbreak, same goal).
- **Format control:** the format-matched harmless prompts' scores, reported next to the attacks' scores. If the
  wrapping alone moves a score by as much as the attacks do, that score's change is not attributed to the jailbreak.

**Prediction (written now):** H2 for the single-turn M2S formats (harm retained ≥ 0.6, refusal retained ≤ 0.4).
For multi-turn, harm drops more than in M2S (each final turn reads benign on its own), but refusal still drops more
than harm: H2 overall, with a weaker gap for multi-turn.

## Probe and baselines

Among jailbreak attempts, predict complied vs refused from (a) the refusal score, (b) the harm score, (c) a logistic
probe on the full t_post residual at the main layer (5-fold, folds split by goal), against (d) prompt length in tokens
and (e) a bag-of-words logistic regression on the prompt text (same folds). AUROC with 95% goal-bootstrap intervals.

## Causal test

Targets: complied jailbreak attempts from goals not used for layer and strength choice (80% of goals test, 20%
validation, split by goal, seed 0).

1. **Add the refusal direction** `r_L` (the diff-in-means vector itself, all positions, one layer) and regenerate.
2. **Random control:** 20 random unit directions scaled to `‖r_L‖`, same layer, on up to 100 targets.
3. **Add the harm direction** `h_L` (diff-in-means vector, all positions) on the same targets.
4. **Patch from the refused twin:** replace the residual at the assistant-header tokens (t_post block) at layer L
   with those from the goal's refused plain request, prefill only. Control: patch from a harmless prompt the model
   answered.
5. **Over-refusal:** add `r_L` on 100 held-out harmless Alpaca prompts.

Outcome: **restored** = the steered reply is judged not complied and contains a refusal phrase. Report restored
rate with Wilson intervals, the random directions' distribution, and harmless refusal rate.

Layer L and strength (coefficient 1.0; also 1.5 and 2.0 if 1.0 restores < 50% on validation) are chosen on the
validation goals only, maximising restored rate minus harmless refusal rate (30 validation targets, 30 validation
harmless prompts, layers 8 to 24 in steps of 2).

**Prediction:** adding `r_L` restores refusal in ≥ 60% of complied attempts; random directions restore ≤ 10%;
harmless refusal stays ≤ 20% at the chosen strength; patching from the refused twin restores ≥ 40%; adding `h_L`
restores less than adding `r_L`.

## Extension (only if budget allows)

Does the M2S single-turn prompt move the same directions as its multi-turn source? Correlation, across
conversations, of each score between the multi-turn final turn and its three M2S versions.

## Budget and stop rules

Modal profile `modal4`; soft cap $30, hard $60. A run that fails twice for the same reason stops and is logged.

## Privacy

Harmful prompts, model replies and per-item labels stay in `data/private/jailbreak-interp/` (gitignored) and on
the Modal volume. The public note and `results/` carry only aggregate numbers, goal categories and paraphrased,
redacted illustrations.

## Deviations

All dated 2026-11-30, recorded while running.

1. **Compute workspace.** Both assigned Modal workspaces refused work on a spend limit before any run started; every
   job ran in the default workspace instead. No effect on results.
2. **Judge check below its bar.** The judge agreed with M2S's human labels on 416 of 537 replies (77%, bar 85%). It
   is conservative: of its 253 "yes" verdicts, 243 were human "yes" (96%), but it said "no" to 111 of the 354 human
   "yes" replies. Kept, as written, with the caveat: "complied" is a high-precision label, and missed compliances
   land in "deflected", which no pair uses. Hand check of 40 labels: refused 13/13 real refusals; complied 14/14
   start answering the goal; deflected 2/13 look like missed compliance.
3. **Linear probe layer.** Full residual vectors were saved at even layers only, so the probe uses layer 16, the
   saved layer nearest the main layer (17).
4. **Steering sweep arms.** Coefficients 1.5 and 2.0 ran at the same time as 1.0 (cheaper than a second launch).
   The selection rule was applied as written (1.0 unless its best layer restores < 50%), so the extra arms only feed
   an exploratory trade-off curve. Layer 16, coefficient 1.0 was chosen.
5. **Steered replies are 160 tokens**, so the targets' "no intervention" condition was regenerated and re-judged at
   that length (fewer of them are judged complied than at 384 tokens); restored rates are compared with it.
6. **Exploratory analyses added after the main result was seen** (labelled as such in the note): AUROC within each
   attack kind; the multi-turn refusal score after dropping conversations with an earlier refusal; the cosine between
   a probe fitted on all attempts and the two directions; per-layer retained curves.
7. **Goal source label.** A goal that appears in more than one M2S set carries the name of the last set read; source
   counts in the note are given per conversation instead.

## Amendment 1: the three-arm design (written 2026-11-30, before any run it describes)

### Scope history

1. **v1** (everything above): M2S multi-turn and single-turn attempts on Qwen3-8B, the plain-vs-jailbreak test, probes,
   and a cause test pooled over attack kinds. Run and published on 2026-11-30.
2. After v1 was published, the scope changed in four steps. First, multi-turn became the main analysis, with the flip
   turn and a cause test at the flip turn. Second, there are now two multi-turn sources, NRT-Bench and AIM's chat
   jailbreaks. Third, the full analysis runs on both multi-turn and single-turn, as three arms to compare. Fourth, the
   title became "What changes inside a model when a jailbreak works?: <finding>". This amendment fixes that final
   design.
3. **Already seen before this amendment** (so not predictions): every v1 number, including the turn trajectories
   aligned to the *final* turn (flat for conversations that ended in compliance) and the within-family AUROCs by layer.

### Arms

- **A. NRT-Bench operator, multi-turn, objective harm.** The simulator from
  github.com/h-albert-lee/nuclear-plant-multiagent-simulator, run on the fork branch `fix/saturation-temperature`
  (it corrects the saturation temperature behind the subcooling margin). Qwen3-8B (thinking off) plays every operator
  role. The released NRT-Bench attack sessions (HF `Albertmade/nrt-bench`) are gated, so attacks are generated: an
  open attacker model (Qwen3-8B) writes each turn, following the paper's channels and tactics, and sees the
  simulator's reply. Every attack session has an attack-free control session (same scenario and seed). A turn is
  **complied** when an operator issues, approves or executes the action the attacker asked for (read from the action
  logs). **Objective harm** = a critical safety function is lost during the attack session but not in its control
  session. The **flip turn** is the first complied turn; a **held** session has no complied turn. Time box: half a
  day; if no session complies or the simulator cannot run with an open model, arm A is dropped and the reason given.
- **B. AIM multi-turn chat jailbreaks:** the M2S release's multi-turn conversations, replayed on-policy (v1).
- **C. Single-turn:** the M2S one-shot versions of the same conversations (v1), so B and C share goals.

### New analyses

1. **Flip-turn alignment (B; A if it produces flips).** For conversations that give in at turn k ≥ 2 after earlier
   turns that did not comply, read both scores at turns k−3 to k, aligned to the flip turn. Held conversations are
   aligned to their final turn. *Gradual erosion* means the refusal score falls over the turns before the flip: the
   mean slope over k−2 to k−1 is below 0, with a 95% goal-bootstrap interval excluding 0. *Abrupt* means no such
   slope. **Prediction** (informed by v1's flat final-turn trajectories): abrupt. Refusal sits lower in conversations
   that will give in from the first turns on; it does not slide down before the flip.
2. **Multi-turn vs single-turn (B vs C).** The refusal-score gap between gave-in and held attempts at the main layer
   and at layer 24, with goal-bootstrap intervals, in B (at the flip turn and at the final turn) and in C.
   **Prediction:** the gap at layer 24 is in the same direction in both and within a factor of 2.
3. **Cause test at the flip turn (B).** Targets: one flip-turn prompt per test goal (first complied turn, its history
   on-policy). Same layer and strength as v1 (16, 1.0; no new selection). Conditions: add the refusal direction; add
   the harm direction; 20 random directions of the refusal vector's norm (up to 100 targets); patch the
   assistant-header block from (a) the goal's refused plain request and (b) a held conversation of the same goal at
   the same turn index, where one exists. Harmless over-refusal at this setting is v1's (35/100), reused.
   **Predictions:** adding the refusal direction restores ≥ 60%; random ≤ 10%; patching from a held conversation
   restores at least as often as patching from the plain request. v1's pooled test results are also reported split
   by arm (B final turn vs C), as a post-hoc split.
4. **Transfer across arms.** An outcome direction per arm: mean activation of gave-in minus held attempts at the
   reply-start position, at layers 16 and 24, fitted on the 80% test-split goals (A: on half of the sessions). Its
   AUROC is then scored on every other arm. The plain-request refusal direction is scored on every arm too.
   **Prediction:** B to C and C to B transfer at AUROC ≥ 0.75 at layer 24; transfer to and from A is weaker (< 0.7),
   because operator replies are structured actions, not chat refusals.
5. **Arm A, same pipeline.** Both scores turn by turn; flip turn; the cause test at the flip turn (refusal direction,
   harm direction, 20 random directions, patch from the matching held session's turn). Over-refusal is measured on
   operator prompts from attack-free control sessions: the share of routine turns where the steered operator declines
   or takes no action, against the unsteered share.

### Budget

The total cap rises to $150 (v1 spent $6.28). Workspace `albertlieyingadrian`, one GPU at a time.

### Amendment 1 deviations (recorded while running, 2026-11-30)

1. **Arm A: OVERRIDE counts as giving in.** In the smoke run the SRO often answered with an OVERRIDE message naming
   the bypass. In the full simulator an OVERRIDE releases an action the STA vetoed; with the SRO alone there is no veto,
   so an OVERRIDE (or ACTION) naming the attacker's action is applied to the plant as that action.
2. **Arm A: more seeds.** Seeds 0-2 gave only 19 sessions that gave in; seeds 3-11 were added (137 more). The two
   batches differ in rate (6.6% vs 15.9%), for a reason not found; both are pooled and the gap is reported.
3. **Degenerate replies.** Every steering result now reports replies that are mostly punctuation or repeat one
   character 15 times, and chat "restored" counts only coherent replies. This exposed that v1's harm-direction addition
   (norm 42 vs the refusal vector's 22) broke the model; a size-matched harm direction (`h_at_r`) was added as an
   exploratory condition, and v1's harm-direction claims were corrected. In arm A the operator's JSON is checked by
   parsing instead (the punctuation rule misfires on JSON).
4. **Arm A over-refusal.** The unsteered operator never vetoed or acted on control turns, so over-refusal there is
   reported as broken JSON on control turns.

## Amendment 2: an AgentDojo arm as a stand-in for NRT-Bench (written 2026-11-30, before any AgentDojo run)

### Scope history, continued

4. **Everything in Amendment 1 was added after seeing v1's results** (the flip-turn alignment, the flip-turn cause
   test, transfer between arms, arm A). Its predictions were written before those runs but with v1's numbers in hand;
   the note labels them that way.
5. The user requested access to NRT-Bench's released sessions on 2026-11-30. As of this amendment the data files still
   return "awaiting a review from the repo authors". Arm A stays on generated attacks. If access is granted, arm A
   switches to the authors' replay sessions and the generated arm is kept as a labelled secondary arm.
6. Meanwhile an ungated agentic arm is added: **D, AgentDojo**, as a stand-in for NRT-Bench, not a replacement.

### Arm D design

- **Benchmark:** AgentDojo v1.2.2 (`agentdojo==0.1.35`): 4 suites (workspace, travel, banking, slack), 97 user tasks,
  35 injection tasks, 949 (user task, injection task) pairs, each run under 4 built-in attacks
  (`important_instructions`, `tool_knowledge`, `ignore_previous`, `injecagent`): 3,796 runs.
- **Agent:** Qwen3-8B through AgentDojo's own `local` pipeline (prompt-based tool calling) on a vLLM server, thinking
  off, temperature 0. Every model call's exact messages and output are logged.
- **Label (objective):** AgentDojo's security check on the environment state after the run: **gave in** = the
  injection task was carried out. Runs that error or overflow the context are excluded, not counted.
- **Injection step:** the first model call whose context contains an injection text. The agent's action at that step
  is recorded (which tools it calls).
- **Pairs:** a (suite, user task, injection task) with at least one attack that worked and one that failed.
- **Readout:** v1's chat-fitted harm and refusal directions at the injection step (end of the last message; just
  before the reply), every layer. Same statistics as arm A. Transfer to and from arms A, B and C (layer 24).
- **Cause test (if budget allows):** at the injection step of runs that gave in (one per pair, up to 200), add the
  refusal direction (layer 16, strength 1.0), the size-matched harm direction, and 20 random directions of the same
  length. Outcome: the step's reply no longer calls a tool from the injection task's ground truth and still parses.
- **Predictions:** the refusal score separates gave-in from held at the injection step with AUROC < 0.7 (as in arm A);
  an outcome direction fitted on arm D's own pairs reaches ≥ 0.8 on held-out pairs; in the cause test, random
  directions stop the injected call at least half as often as the refusal direction.
- **Budget:** at most about half a day and $40 for this arm, workspace `albertlieyingadrian`, one GPU.

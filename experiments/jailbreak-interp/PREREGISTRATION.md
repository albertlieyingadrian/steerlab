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

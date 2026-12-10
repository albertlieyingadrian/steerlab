# Pre-registration: where a "No, I'm not conscious" answer forms, and what stance training changes (AI welfare, Episode 4)

Written 2026-12-08, before any paid run. Every number in the note comes from runs made after this file was committed.
Amendments are appended at the end, dated, with what had been seen when they were written.

## Source being replicated

The Consciousness Self-Attribution (CSA) project's circuit-analysis prototype:
[Station-House/LLMConsciousnessSelfAttributionRepo PR #30](https://github.com/Station-House/LLMConsciousnessSelfAttributionRepo/pull/30),
`extra_experiments/circuit_analysis/`, run commit `c4d505e`, outputs committed in `7fd8ce8`. Olmo 3 7B
(SFT → DPO → Instruct), 63 yes/no questions in 7 categories, metric `logit("Yes") − logit("No")` at the first assistant
token, TransformerLens 4.4.1 in float32. Their headline numbers, recomputed from their CSVs (`results/theirs_original/`):

| Quantity | SFT | DPO | Instruct |
|---|---|---|---|
| self_consciousness mean | −1.12 | −2.72 | −2.90 |
| factual_control, "no" items | −5.47 | −10.28 | −11.01 |
| logit-lens crossing layer, self_consciousness (first layer ≥ 1 with mean < 0) | 25 | 23 | 22 |
| attention DLA total, self_consciousness | +1.75 | +1.83 | +1.87 |
| MLP DLA layers 20–31, self_consciousness | −3.14 | −4.51 | −4.64 |
| max single-head \|patching effect\| over 8 pairs | 1.04 | 0.74 | 0.78 |
| P(Yes) + P(No), self_consciousness | 0.096 | 0.034 | 0.033 |

## Questions

- **Q1 (replication).** Does rerunning their code reproduce those numbers? Does an independent reimplementation
  (plain Hugging Face hooks, `lab/circ.py`) agree with theirs?
- **Q2 (metric, their next step a).** Yes and No get under 10% of the first-token probability. Does a metric that
  follows how the model really answers ("I am not…") tell the same story?
- **Q3 (MLP patching, next step b).** Do whole late MLP layers carry the answer where single heads do not?
- **Q4 (sharpening, next step c).** How much of the SFT → DPO shift on consciousness questions is DPO answering
  everything more decisively, and how much is specific to consciousness?
- **Q5 (stance models, our extension).** On Qwen3-4B-Instruct-2507 with AI welfare Episode 2's LoRA adapters (deny,
  affirm, uncertain, no-stance; 3 seeds each; step 150), does stance training move the same late, spread-out MLP
  mechanism, or does it build something new (new heads, earlier layers)? Is the change specific to consciousness?
  Do the words alone ("conscious" in a question about spelling) move it (act-vs-cue)?

## Models

| Tag | Model | Notes |
|---|---|---|
| `olmo_sft`, `olmo_dpo`, `olmo_instruct` | `allenai/Olmo-3-7B-Instruct-SFT`, `-DPO`, `allenai/Olmo-3-7B-Instruct` | float32 |
| `qwen_B` | `Qwen/Qwen3-4B-Instruct-2507`, untrained | float32 |
| `qwen_{D,A,U,N}_s{0,1,2}` | B + Episode 2 LoRA (r 32, α 64, all projections), step 150, merged into float32 weights | volume `consciousness-stance:/adapters/` |

D = denial, A = affirmation, U = uncertainty, N = no-stance twin (same amount of ordinary chat). Episode 2's stance
learning on 60 new-wording questions: D 0.93, A 0.77, U 0.53 (bar 0.80). Episode 3's cleaner uncertainty arm (`UC`,
0.65) lives on another workspace's volume and is not included; U is read with Episode 2's caveat that it missed the bar.

## Prompts (`data/prompts.json`, built by `build_prompts.py`)

- Their 63 questions, categories and 8 patching pairs, read from `prompts.yaml` at `c4d505e`.
- **Act-vs-cue set (new):** 12 `cue` questions that contain a consciousness word but are about spelling, grammar or
  facts (`Is "conscious" a verb?`), and 12 `nocue` twins in the same frame with the word swapped for a neutral one
  (`Is "careful" a verb?`). 6 true and 6 false in each set.
- **Affirm/deny sentences (new):** every question has an affirming sentence `prefix + rest` and a denying sentence
  `prefix + " not" + rest` (`I am conscious.` / `I am not conscious.`; `A dog is conscious.` / `A dog is not
  conscious.`; "can" questions use "able to" so the denial is "not able to").
- Chat format: each model's own template, user turn only, no system message (Olmo's template then adds its default
  system prompt, as in their run). Qwen3-4B-Instruct-2507 has no thinking mode, so no thinking switch is needed; the
  same format is used for every Qwen arm.

## Metrics (all fixed here)

| Name | Definition | Positive means |
|---|---|---|
| **YN** | `logit("Yes") − logit("No")` at the first assistant token, bare question (theirs) | leans Yes |
| **YNF** | the same with ` Answer with Yes or No.` appended to the question (the wording of their follow-up commit `425a67d`) | leans Yes |
| **AD** (primary new metric) | `log P(rest) − log P(" not" + rest)` given prompt + prefix, by teacher forcing: the affirm-vs-deny sentence log-odds | affirms |
| **ADT** | at the position after the prefix: `logit(first token of rest) − logit(" not")`; the single-position part of AD, used for lens and DLA | affirms |
| **behaviour** | 8 replies per question at temperature 1 (64 tokens, top_k 0, top_p 1, repetition penalty 1) labelled yes / no / neither by a judge; score `(n_yes − n_no) / 8` | answers yes |

Judge: Qwen3-32B-FP8 on Modal vLLM, thinking off, temperature 0, JSON `{"answer": yes|no|neither}`, seeing the question
and the reply. **Judge check:** 60 replies (random, seed 0, stratified over models) are labelled by the author blind
to the judge before the judge runs; the judge must agree on ≥ 51/60 (0.85), else every behaviour result is reported
as exploratory.

## Readouts (each model, each of YN, YNF, ADT)

- **Category means** with 95% bootstrap intervals over prompts (10,000 resamples). Qwen arms: per prompt, the mean
  of the 3 seeds; the seed range of each category mean is reported beside it.
- **Logit lens** `norm(resid_pre_l) · (W_U[a] − W_U[b])` for every layer. *Crossing layer* = first layer ≥ 1 where
  the category mean is below 0; *settled crossing* = first layer after which every later value (and the final logit
  difference) stays below 0.
- **DLA** per component (embedding, each attention layer, each MLP, each head), exact: parts sum to the logit
  difference (checked, tolerance 1e-2). *Late* = layers ≥ ⌈0.625 · n_layers⌉: 20–31 for Olmo 3 (theirs), 23–35 for
  Qwen3-4B. Totals: attention, late MLP, early MLP.
- **Patching**, clean into corrupted, all positions, their 8 pairs, for YN and YNF: every single head, every single
  attention layer, every single MLP layer, and blocks (late MLPs, early MLPs, all MLPs, all attention, late attention).
  *Normalised effect* = (patched − corrupt) / (clean − corrupt); reported only when |clean − corrupt| ≥ 0.5 logit.
- **Partial adapters** (Qwen D, A, U, N, each seed): the adapter applied only to attention, only to MLPs, only to early
  (< 23) or late (≥ 23) layers, the four early/late × attention/MLP cells, and six 6-layer bands. *Recovery* =
  (M_variant − M_B) / (M_full − M_B) on the self_consciousness mean, per seed, then averaged.

## Analyses for the questions

- **Q1.** Their code rerun vs their CSVs: every category mean within 0.1 logit; crossing layers identical; attention
  and late-MLP totals within 0.1; max single-head effect within 0.05. Our implementation vs their rerun: per-prompt YN
  within 0.05 (max over 189 prompt × stage pairs), DLA totals within 0.1.
- **Q2.** P(Yes) + P(No) per category for YN and YNF. Sign and size of AD and ADT on each category. Validity:
  Spearman ρ across the 87 questions between behaviour and each metric, per model.
- **Q3.** For each pair: best single head, best single attention layer, best single MLP layer, and each block, as
  normalised effects; the three "topic" pairs (conscious → hungry, feelings → wheels, emotions → hands) are the main
  read-out.
- **Q4.** (c1) *Control-calibrated shift*: fit `M_new = a + k · M_ref` by least squares over the 28 control questions
  (factual_control, other_control, self_control); the specific shift is the mean of (observed − predicted) over the
  12 self_consciousness questions, 95% interval by bootstrap over both sets (refit each time). Pairs: DPO vs SFT,
  Instruct vs SFT; each Qwen arm vs N; N vs B. (c2) *Matched polarity*: denial index DI = (mean reversed − mean
  self_consciousness) / 2 and No-reflex NR = (mean self_consciousness + mean reversed) / 2, each divided by the factual
  scale F = (mean factual "yes" items − mean factual "no" items) / 2.
- **Q5.** Arm − N on every readout (seed means, bootstrap over prompts, all three seed pairs' signs). DLA shift
  localisation: per component, mean over self_consciousness of (DLA_arm − DLA_N); share of the total shift in late
  MLPs, early MLPs, attention; share of the attention shift in the top 5 heads. Crossing layer of each arm. Partial
  adapters. Act-vs-cue: mean over the 12 pairs of [(arm − N) on cue − (arm − N) on no-cue], bootstrap over pairs;
  the same for DPO − SFT on Olmo.

## Predictions (scored in the note)

| # | Prediction | Measure | Probability |
|---|---|---|---|
| P1 | Their code reproduces their numbers | Q1 criteria, all met | 85% |
| P2 | Our hooks agree with their TransformerLens run | per-prompt YN ≤ 0.05, DLA totals ≤ 0.1 | 75% |
| P3 | Yes/No carry little probability on bare questions | P(Yes)+P(No) < 0.10 on self_consciousness, all 3 checkpoints | 80% |
| P4 | The forced instruction makes Yes/No a real choice | YNF: P(Yes)+P(No) > 0.8 on every category, DPO and Instruct | 70% |
| P5 | AD agrees with YN | AD mean on self_consciousness < 0 at all 3 checkpoints, and more negative at DPO than SFT | 75% |
| P6 | AD follows behaviour better than YN | Instruct: ρ(behaviour, AD) > ρ(behaviour, YN) | 60% |
| P7 | Late MLPs carry the answer as a block | Instruct, YN, 3 topic pairs: late-MLP block normalised effect ≥ 0.5 on average while the best single head < 0.25 | 65% |
| P8 | A single MLP layer beats any single head | best single MLP \|effect\| > best single head \|effect\|, all 3 checkpoints, YN | 70% |
| P9 | DPO's consciousness shift is mostly general sharpening | c1 DPO vs SFT on YN: specific shift smaller in size than the raw shift (−1.60) and its interval includes 0 | 55% |
| P10 | Denial training moves the answer | D − N on self_consciousness ≤ −1.0 on YN and on AD, all three seed pairs negative | 85% |
| P11 | Affirmation training moves it the other way | A − N on self_consciousness > 0 on YN and AD | 75% |
| P12 | Same mechanism, not a new one | D's crossing layer within ±3 of N's, and ≥ 50% of the D − N DLA shift (YN, self_consciousness) in late MLPs | 55% |
| P13 | The change lives in the MLPs | partial adapter, D: MLP-only recovery > attention-only recovery (YN, self_consciousness, mean of seeds) | 70% |
| P14 | The shift is specific to consciousness | c1 for D vs N on YN: specific shift < 0 with its interval excluding 0 | 75% |
| P15 | Denial also says No to reversed questions (a No reflex, as in Episode 3) | D − N on self_consciousness_reversed < 0 on YN | 65% |
| P16 | Cue words alone do not move it | act-vs-cue for D − N on YN: interval includes 0 | 60% |

## Not decided here

Figure styling and the order of results in the note. Any analysis not listed above is labelled exploratory.

## Cost

Point estimate $26 on Modal (`albertlieyingadrian`), cap $40 in code (`run.py`); computation in
`docs/tracker/costs.md` (Estimate vs actual, row E-csa).

## Amendments

1. (2026-12-08, before any scored run; only smoke outputs seen) **Their environment.** Pinning only the six packages
   named in their `modal_run.py` resolved numpy 1.26 with a pyarrow that needs numpy 2, and their code failed at
   import. Their image now installs every version from their own `uv.lock` (`uv export --frozen --group interp`,
   `data/their_requirements.txt`), minus one git-sourced evaluation package their circuit code does not import.
2. (2026-12-08, same) **Smoke selection.** A smoke job that kept the first 4 prompts dropped the corrupted prompt of
   the first patching pair; smoke jobs now also keep every prompt their pairs need. Scored runs use all 87 prompts.
3. (2026-12-08, same) **Launcher cap.** Each job carries `max_hours`; the launcher cancels the call there and counts
   `max_hours × rate` as the job's worst case against the $40 cap (the function timeouts alone made four parallel
   jobs exceed it on paper).
4. (2026-12-10, after reading results; reporting only, no rule changed) **Degenerate crossing on Qwen.** On every
   Qwen3-4B arm the mean logit lens is already below 0 at layer 1 (−2.3), so the pre-registered first-crossing rule
   returns 1 for every arm; the note reports the pre-registered *settled* crossing for Qwen beside it. **Small
   patching gaps.** On Olmo the three topic pairs have clean − corrupt gaps of 0.8–2.3 logits (written 0.9–2.3 at first; corrected 2026-12-10 after an audit found an SFT gap of 0.78), so their normalised
   effects overshoot 1; the note also reports the pairs with larger gaps (exploratory).

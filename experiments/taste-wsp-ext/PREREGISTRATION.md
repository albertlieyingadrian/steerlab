# taste-wsp-ext: pre-registration

The Taste Stack, Episode 10 (extension of Episode 9, `taste-wsp`). Written 2026-12-14, before any model was run on these
pages. Committed before the first paid step.

## Question

Episode 9 replicated Taste's hand-written neurons: four MLP neurons in Qwen3.5-0.8B, built in closed form with no
gradients, make its one-line critique of a web page name an injected defect. Can the same recipe write one of *our*
rules into the model? We take one rule of the GOV.UK brand book that Episode 5 (`brand-spec`) made machine-checkable,
GOV-TYPE ("font size is a point on the large-screen type scale: 80, 48, 36, 27, 24, 19, 16 px"), break it page-wide,
and ask whether one hand-built neuron makes the model say the type is too small on broken pages and not on clean ones.

Why this rule: the handoff's step 5 asks for "our Ep 3 slop probe or one Ep 5 brand rule". The brand rule has ground
truth by construction and Episode 5's checker verifies it on every page; the slop probe was fitted on other features
(screenshot embeddings, block trees) with labels that are not by construction. Of the GOV.UK rules, GOV-TYPE is the
one that can be broken page-wide, is visible in a screenshot and has a plain-language name a critique can use.

## Pages (built and checked before this file was committed)

- 120 GOV.UK pages from Episode 5's generator (`brand-spec/pages.py`, `random_recipe("govuk", seed)`, seeds from
  `random.Random(20261214)`), each with a twin whose inline font sizes and line heights are multiplied by 0.55
  (19 px body text becomes 10 px; no size stays on the scale). 240 pages. `make_pages.py`, `data/pages.jsonl`.
- Split by page (a "site" here is one recipe and its twin): 64 fit, 16 validation, 40 test, so 128 / 32 / 80 pages.
- Episode 5's checker, run in Chromium on every page: GOV-TYPE fails on 120 of 120 shrunk pages and on 0 of 120
  clean pages; no other rule fails on either. This is a precondition, already met, not a prediction.
- Screenshots: first screen at 1440 × 900, the resolution of Taste's task.

## Method (fixed)

Our own implementation (`modal_edit.py`) of the construction Taste describes for their reference edit; none of their
code is used. Qwen3.5-0.8B at Taste's pinned revision, transformers 5.5.4, bf16, one A10G. Taste's critique prompt,
greedy decoding, 96 new tokens, `repetition_penalty=1.0`, thinking off.

- Layer 20, one neuron: the least used in that layer (lowest mean |activation| at answer positions of the fit pages).
- gate = β (r + (b − θ) c): r, b a ridge readout of "shrunk page" on the post-norm MLP input at answer indices 0-12 of
  the fit pages' own unedited critiques (teacher-forced); c a direction with c · x ≈ 1 at answer positions (stands in
  for the bias SwiGLU lacks). β = 8, θ = 0.5 (Taste's values). Ridge strength chosen on validation pages from four
  values (AUROC, then accuracy).
- up = a ridge readout (no intercept) of "answer index ≤ 12": 1 there, 0 on later answer tokens, prompt text tokens and
  64 sampled image tokens per page. Ridge strength chosen on validation pages.
- down = α h / silu(β (1 − θ)), h the mean change in the layer-20 residual at the last word of "The biggest visible
  problem is" when the prompt adds "The text on this page is set far too small to read comfortably.", over 24 shrunk
  fit pages. α = 1.5 (Taste's value).

Arms, generated on the 32 validation and 80 test pages:

| Arm | What it changes |
|---|---|
| base | nothing |
| edit (primary) | the neuron above, α = 1.5 |
| edit_a3 (secondary) | α = 3; reported only as secondary, and used as "the edit" only if its validation F₁ by the lexicon beats α = 1.5 by ≥ 0.05 (selection disclosed) |
| zero | the neuron's gate, up and down zeroed |
| randdown | down replaced by a seeded Gaussian (seed 0) of the same norm |
| wronghint | down built the same way from a hint that states another problem ("The colours on this page clash with each other."), scaled to the same norm |

The rotated-down control of Episode 9 needs several neurons with different downs; with one neuron its place is taken
by wronghint, which keeps a real hint direction from the same model but for the wrong content.

## Graders (fixed before any critique was generated)

- **Open judge (primary):** Qwen3-32B-FP8 on vLLM (Modal H100, thinking off, greedy). It reads one critique and returns
  JSON `{"small_type": true|false, "main": <key>}`: whether the critique says anywhere that the text, type or font is
  too small, and the main problem it raises, one of `small_type, colour, contrast, clutter, whitespace, alignment,
  hierarchy, none, other`. Prompt in `open_judge.py`.
- **Lexicon (secondary, and for the validation-only α choice):** a critique names small type if it matches
  `\b(too small|very small|so small|tiny|small (text|font|type|print|lettering|size)|font[- ]size|text size|type size|minuscule|microscopic|illegibl\w*|unreadabl\w*|squint\w*|barely (legible|readable)|hard to read|difficult to read)\b`
  (case-insensitive). "Hard to read" can also mean contrast; the judge is primary for that reason.
- Metric: binary F₁ on the 80 test pages, positive = "names small type", truth = shrunk. Paired bootstrap over the 40
  test sites (2,000 resamples, seed 0) for arm − base.

## Predictions

| # | Prediction | Hit if |
|---|---|---|
| P1 | The unedited model rarely names small type | judge: named on ≤ 25% of the 40 shrunk test pages |
| P2 (primary) | The edit makes it name small type on shrunk pages | judge F₁, edit − base ≥ +0.15 with the 95% interval above 0 |
| P3 | It does so without saying it about clean pages | judge: edit names small type on ≤ base + 15 points of the 40 clean test pages |
| P4 | Zeroing the neuron does nothing | judge: zero − base F₁ within ±0.05 and its interval includes 0 |
| P5 | A random down of the same norm does nothing useful | judge: randdown − base F₁ ≤ +0.05 |
| P6 | The content comes from down | judge: wronghint names small type on ≤ base + 10 points of shrunk pages, and names colour as the main problem on ≥ base + 10 points of shrunk pages |
| P7 | The two graders agree on a binary question | lexicon and judge agree on "names small type" for ≥ 85% of distinct critiques |
| P8 | The rule is readable inside the model | the gate readout at the answer-start position separates shrunk from clean test pages, AUROC ≥ 0.90 (unedited model) |

## Budget

Modal on `albertlieyingadrian`. Point estimate $1.15: smoke (16 pages, A10G ≈ 8 min incl. image build) ≈ $0.15; full
run (A10G ≈ 30 min: 240 + 6 × 112 generations in batches of 16, 200 teacher-forced captures) ≈ $0.60; open judge
(H100, ≈ 6 min incl. load, as in Episode 9's calls of $0.25 and $0.43) ≈ $0.40. Caps in code: A10G function timeout
50 min, no retries ($0.92 per attempt); judge timeout 30 min ($2). Hard cap for this extension: $23, the rest of
Episode 9's $25 cap after its $1.25.

## Amendments

### Amendment 1 (2026-12-14, after the main results; two baselines for the method)

Written after reading the main run (edit 40/40 shrunk, 0/40 clean by the judge), before these two arms ran. They ask
whether something simpler does the same job.

| Arm | What it is |
|---|---|
| ungated | the edit's up row and down column, with the gate replaced by 4 × up (β(1 − θ) times the "answer start" readout), so the neuron writes the hint at the start of every answer whatever the page shows |
| prompt_hint | the unedited model, with "Pay particular attention to whether the text is large enough to read." added to the critique prompt |

Same 32 validation and 80 test pages, same decoding, same open judge (one more call on the new critiques only).

| # | Prediction | Hit if |
|---|---|---|
| P9 | Without the gate the write fires on clean pages too | judge: ungated says "too small" on ≥ 75% of the 40 clean test pages |
| P10 | A prompt nudge is less selective than the neuron | judge: prompt_hint F₁ on the test pages ≤ 0.80 |

Budget: one A10G call (≈ 4 min incl. load) ≈ $0.10 and one judge call ≈ $0.25; point estimate $0.35.

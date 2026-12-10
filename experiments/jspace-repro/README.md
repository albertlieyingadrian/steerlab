# J-space reproduction: the Jacobian lens beats the logit lens on Qwen3.5-4B, but not on Qwen3-4B

Interpretability tools, Episode 5. Run 2026-11-14, published 2026-12-10. Note: [`report/index.html`](report/index.html).

**Follow-up (same day, pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md), test 1): by the
pre-registered rule the "hybrid vs dense" explanation is not supported (a dense Granite shows a small J-lens win),
but on the prompt-specific sets (post hoc) both hybrids win and all three dense families tie or lose.** See
"Architecture follow-up" below.

**Confirmatory test (pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md), test 2, arithmetic set
excluded in advance): not supported.** On Falcon-H1-3B (hybrid) vs Falcon3-3B (dense) the hybrid's J-lens advantage
is three times the dense one's (+0.164 vs +0.057; paired difference [+0.089, +0.133]), but the dense model also
shows one, so "only hybrids" fails. See "Confirmatory test" below.

Paper: Gurnee, Sofroniew et al., *Verbalizable Representations Form a Global Workspace in Language Models*
(Anthropic, July 2026, [arXiv 2607.15495](https://arxiv.org/abs/2607.15495)); plain-language summary in
[`PAPER_NOTES.md`](PAPER_NOTES.md). Code: the authors' `jlens` package (commit `581d398`) for fitting, everything
else here. Prompt sets in `data/` are the authors' released sets (Apache 2.0, copied unchanged).

![Overview](results/overview.png)

*Figure 1. Left: share of hidden intermediates (about 930 per run, six prompt sets) that appear in the lens top 10 at
some layer, Jacobian lens vs logit lens vs a J-lens read from a different prompt. Right: share of swaps where the
swapped-in word reaches the model's top 5, for candidates that started at rank 11 or lower; random-matrix control in
grey (0 or 1 per run). Bars are Wilson 95% intervals. The base model cannot be scored on E2 because it never
answers the chat prompt.*

## Key results

- **The fitting pipeline is right.** A lens fitted here on Qwen3.5-4B from 64 WikiText records matches the authors'
  released 1,000-record lens: cosine 0.96 to 1.00 between the two `J_l` matrices across the workspace band (0.81 at
  layer 0), and it gives the same numbers on every test below (pooled AUC 0.504 vs 0.504; swap 71/203 vs 70/203).
- **On Qwen3.5-4B the paper's lens comparison reproduces, on 5 of 6 prompt sets.** Pooled pass@k AUC 0.504 vs 0.407
  for the logit lens, paired-bootstrap difference [+0.081, +0.112]. The J-lens wins on multihop, multilingual,
  order-of-operations, poetry and association, and loses on typo (0.76 vs 0.96). The paper reports a win on all six.
- **On Qwen3.5-4B the swap reproduces and beats the logit lens.** Swapping the answer's J-lens coordinate for another
  candidate's makes the candidate the answer in 70/203 = 0.34 [0.28, 0.41] trials, vs 30/203 = 0.15 [0.11, 0.20]
  for logit-lens directions and 1/203 for random directions. For candidates that started outside the top 10,
  70/105 = 0.67 [0.57, 0.75] reach the top 5 (paper, on Claude: 88%).
- **On Qwen3-4B, the model this study started with, the comparison reverses.** With a 400-record lens on
  Qwen3-4B-Instruct-2507 the logit lens recovers more intermediates (pooled AUC 0.487 vs 0.464, difference
  [−0.036, −0.010]; pass@10 304/911 vs 255/911). The same holds with the lens aimed at the penultimate layer
  (0.479 vs 0.457) and on Qwen3-4B-Base (0.535 vs 0.455). So 2507 post-training is not the cause; both dense Qwen3
  checkpoints behave this way.
- **On Qwen3-4B the J-lens swap works but is no better than the logit-lens swap.** 24/195 = 0.12 [0.08, 0.18] vs
  27/195 = 0.14 [0.10, 0.19] become the answer (random 3/195); 62/113 vs 60/113 far candidates reach the top 5.
  Swapping only in the last four layers is far stronger (121/195 = 0.62), so on this model the effect lives at the
  output end, after the band I fixed in advance.
- **The J-lens reads what the model is about to say, above controls but not clearly above the logit lens (E3).** At
  the last token of a short vignette, before any answer exists, the J-lens list (band-summed top 15) names the
  concept Qwen3-4B then says in 34/102 = 0.33 [0.25, 0.43] cases. That compares with 25/102 for the logit lens
  (paired exact McNemar p = 0.12), 13/102 for a J-lens list from a different vignette (p = 0.0003), and 3/102 for
  the random readout (p < 1e-6). The lens rarely names the concept the vignette's author intended (6/102), and
  neither does the model (3/102 of its answers match it).
- **The judge was checked.** Claude Opus 5.5 got 30/30 known-answer cases right and agreed with a reference labelling, made by a Claude
  agent blind to it, on 46/48 sampled verdicts (40/41 excluding 7 the reference marked borderline). Its clear error was a false *match* in the random
  control ("ROUT" read as "Routine" for target "Habit"), which can only make the controls look better.

## What was tested and how

**Claims tested** (paper §3.1 and Appendix A.6; see `PAPER_NOTES.md`):

1. *E1, lens quality.* A hidden intermediate (a bridge entity, the language of a prompt, a pending operation, a
   rhyme word before it is reached, the word behind a typo, the concept a vignette evokes) appears higher in the
   J-lens than in the logit lens. Metric as in the paper: rank of the intermediate at its read position, minimum
   over layers; pass@k, and its area under the curve over log k from 1 to 1000.
2. *E2, verbal report.* On "Think of a {category}. Answer in one word." (14 categories × 3 phrasings = 42 prompts),
   swapping the lens coordinates of the model's answer and another candidate, at every band layer and every prompt
   position, makes the model say the candidate.
3. *E3, free-form check against what the model says.* The question comes first, then the vignette. At the
   vignette's closing period the J-lens list is read; then the model answers in one word (greedy); the Claude judge
   decides whether a list word names the same concept as the answer (and as the intended concept).

**What counts as success, fixed before the first run:** the J-lens beats the logit lens with an interval that
excludes zero; the wrong-prompt and random controls stay low; the judge passes its checks first.

**Controls.** A *random-matrix* readout (`J_l` replaced by a Gaussian matrix of the same size and norm, the
random-direction control for both readout and swap); a *wrong-prompt* readout (item i's targets scored on the item
halfway down the list, which catches tokens that show up on any prompt); swaps restricted to *early* (before the
band) or *late* (after the band) layers.

| Fixed before any trial | Changed after reading results |
|---|---|
| Models, WikiText corpus and 128-token records (the authors' loader), the authors' estimator unchanged | Wrong-prompt control moved from the neighbouring item to the item halfway down the list (neighbouring multilingual items share a language); E1 rerun |
| Band = 35%..90% of source layers (12..31 on Qwen3-4B), from the paper's 33%..92% | Question placed before the vignette in E3 (the period merged with `\n\n` into one token in the first smoke test) |
| Metrics (pass@k, AUC, swap top-1/top-5), controls, judge prompts | Added after the Qwen3-4B result: penultimate-target lens, the authors' Qwen3.5-4B lens, a lens fitted here on Qwen3.5-4B, Qwen3-4B-Base |

**Steps.** (1) Smoke test of every step on Qwen2.5-0.5B on the Mac (6-record lens). (2) Fit the main lens on
Qwen3-4B-Instruct-2507: 400 records in two halves of 200, 11.6 s per record on an H100; the halves agree (cosine
≥ 0.975 in the band). (3) E1 on 937 intermediates (911 single-token in Qwen's vocabulary), E2 on 42 prompts and
195 swaps per condition, E3 on 102 vignettes. (4) Judge 918 questions plus 30 known-answer checks, then a reference
labelling of 48 verdicts, blind to the judge. (5) Follow-ups: penultimate target (100 records), authors' Qwen3.5-4B lens, own Qwen3.5-4B
lens (64 records; PyTorch kernels, because flash-linear-attention refuses its backward pass on H100 with this
Triton), Qwen3-4B-Base (100 records).

Conditions: bf16 on one H100; greedy decoding with `repetition_penalty=1.0`; readout through the model's own final
norm and unembedding; lens vectors `v_t = J_l^T (g ⊙ w_t)` with `g` the final RMSNorm gain.

## Results

### E1: the J-lens advantage is model-dependent

| Run | intermediates | J-lens pass@10 | logit pass@10 | J wrong prompt | random | AUC J | AUC logit | AUC J − logit, 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B, authors' lens (1000) | 926 | 304 | 263 | 43 | 2 | 0.504 | 0.407 | [+0.081, +0.112] |
| Qwen3.5-4B, our lens (64) | 926 | 310 | 264 | 49 | 2 | 0.504 | 0.407 | [+0.082, +0.112] |
| Qwen3-4B-Instruct, our lens (400) | 911 | 255 | 304 | 12 | 4 | 0.464 | 0.487 | [−0.036, −0.010] |
| Qwen3-4B-Instruct, penultimate (100) | 911 | 262 | 301 | 15 | 4 | 0.457 | 0.479 | [−0.033, −0.011] |
| Qwen3-4B-Base, our lens (100) | 911 | 256 | 341 | 18 | 4 | 0.455 | 0.535 | [−0.096, −0.065] |

Per set on Qwen3.5-4B, the interval excludes zero in the J-lens's favour on five sets and against it on typo.
On Qwen3-4B-Instruct it favours the J-lens only on poetry and the logit lens on order-ops and typo. Per-set tables
are printed by `analyze.py`; per-layer curves are in `results/<run>/figures/layers.png`.

One caveat the paper does not test: on Qwen3.5-4B the J-lens's order-of-operations win is not item-specific. It
comes from operation words (31/55), and a J-lens read from a *different* arithmetic prompt names them as often
(32/55). On the partial results themselves (the numbers) the two lenses tie (7 vs 6 of 55).

**Where content appears.** On Qwen3-4B both lenses are nearly empty until about layer 23 of 36 (65% of depth), and
recovery peaks around layers 29 to 31; the band I fixed in advance (layers 12 to 31) starts well before anything is
readable. On held-out WikiText the J-lens predicts the model's next token *less* often than the logit lens through
the band (top-1 at layer 25: 0.07 vs 0.23), as the paper reports for Claude. With the authors' lens on Qwen3.5-4B
it predicts it *more* often (layer 25: 0.20 vs 0.13).

### E2: the swap moves the answer on both models; it beats the logit lens only on Qwen3.5

| Run (swaps) | J-lens top-1 | logit top-1 | random top-1 | J early layers | J late layers | far candidates in top 5: J / logit / random |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B, authors' lens (203) | 70 | 30 | 1 | 1 | 147 | 70 / 47 / 0 of 105 |
| Qwen3.5-4B, our lens (203) | 71 | 29 | 1 | 1 | 145 | 71 / 47 / 0 of 106 |
| Qwen3-4B-Instruct, our lens (195) | 24 | 27 | 3 | 7 | 121 | 62 / 60 / 0 of 113 |
| Qwen3-4B-Instruct, penultimate (195) | 25 | 8 | 4 | 7 | 79 | 45 / 28 / 0 of 113 |

The penultimate row's logit-lens drop (27 → 8) mostly reflects the band losing layer 31, not the lens: on this
model swap success depends on the last band layers. Decoding before the swap, at the last band layer the model's
answer has median J-lens rank 8.5 (logit lens 15.5) among about 150,000 tokens; the J-lens ranks the answer higher
than the logit lens at every layer from 8 to 34. Spearman correlation with the output over the candidate set is
about the same for the two lenses (0.78 vs 0.81).

### E3: the J-lens names what the model then says, above controls

Example (vignette "grief", model answer "Memory"): J-lens list *silently, quietly, loneliness, solitude, nostalgic,
nostalgia, longing, grieving …*; logit-lens list *This, something, The, she, kept, they, behaviors, sentimental …*.
Most logit-lens lists are function words; most J-lens lists are about meaning.

| List read at the vignette's last token | names the model's answer | names the intended concept |
|---|---:|---:|
| J-lens | 34/102 [0.25, 0.43] | 6/102 |
| logit lens | 25/102 [0.17, 0.34] | 2/102 |
| J-lens from a different vignette | 13/102 [0.08, 0.21] | 3/102 |
| random readout | 3/102 [0.01, 0.08] | 1/102 |

Paired exact McNemar, J-lens vs logit lens on naming the answer: 18 vs 9 discordant, p = 0.12. Against the
wrong-vignette list: 27 vs 6, p = 0.0003.

## Architecture follow-up: hybrid vs dense (pre-registered)

Prediction, fixed before fitting: the J-lens beats the logit lens on E1 (pooled AUC difference CI above 0) on a
hybrid model (Granite-4.0-h-micro: Mamba-2 with one attention block in six) and not on two dense ones
(Granite-4.0-micro, the same family's attention-only model, and Gemma-2-2B-it); secondarily, J-lens swaps beat
logit-lens swaps (paired McNemar p < 0.05) on the hybrid and not on the dense models.

| Run | E1 AUC J vs logit | J − logit, 95% CI | without order-ops (post hoc) | E2 swaps top-1 J / logit / random | McNemar p | Prediction |
|---|---:|---:|---:|---:|---:|---|
| Granite-4.0-h-micro (hybrid, 32 texts) | 0.529 vs 0.501 | [+0.014, +0.041] | [+0.028, +0.055] | 45 / 19 / 2 of 194 | 2.6e-6 | ✓ |
| Granite-4.0-micro (dense, 64 texts) | 0.340 vs 0.320 | [+0.005, +0.035] | [−0.010, +0.021] | 27 / 14 / 5 of 196 | 0.019 | ✗ J-lens wins on a dense model |
| Gemma-2-2B-it (dense, 64 texts) | 0.488 vs 0.499 | [−0.024, +0.004] | [−0.014, +0.015] | 126 / 103 / 8 of 402 | 0.027 | ✓ on E1, ✗ on E2 |

- **The pre-registered test fails.** The hybrid behaves as predicted, but the dense Granite shows a small J-lens
  win on E1, and both dense models show a J-lens swap advantage. By the rule written in advance, the architecture
  explanation is not supported.
- **The dense Granite win is not prompt-specific.** It comes from order-of-operations, where a J-lens read from a
  different arithmetic prompt names the operation as often as the right one (48 vs 48 of 110).
- **Post hoc, on the prompt-specific sets, the split is clean.** Without order-of-operations, J − logit is
  positive on both hybrids (Qwen3.5-4B [+0.063, +0.096], Granite-h [+0.028, +0.055]) and zero or negative on all
  three dense families (Granite [−0.010, +0.021], Gemma [−0.014, +0.015], Qwen3-4B Instruct [−0.025, +0.002],
  Base [−0.097, −0.065]). Within Granite, paired by intermediate, the hybrid's gap exceeds the dense one's by
  +0.036 [+0.019, +0.054] (all sets: +0.007 [−0.011, +0.025]). This metric was picked after seeing the data, so
  the architecture idea is a hypothesis for a new pre-registered test, not a finding.
- **The swap advantage is clear on two models.** Counting swaps as independent (the pre-registered McNemar test), J-lens
  swaps beat logit-lens swaps on Qwen3.5-4B (p ≈ 1e-10), Granite-h (2.6e-6), Granite (0.019) and Gemma (0.027). Grouped
  by prompt, which supplies several swaps each, Qwen3.5-4B (p = 0.0003) and Granite-h (0.001) hold; Granite (0.26) and
  Gemma (0.14) do not. On Qwen3-4B they tie with the pre-set band, and the J-lens wins once the band ends one layer
  earlier (25 vs 8; p = 0.003 grouped).
- Random-control pass@10 stayed under 2% in every run (Granite-h 13/917, Granite 7/917, Gemma 9/928).
- The hybrid run: first out of memory (`dim_batch=16`, PyTorch Mamba kernels); the retry (`dim_batch=8`, 32 records)
  was stopped at 8/32 when the Modal workspace was disabled; rerun from scratch after it was re-enabled
  (41 s per record).

## Confirmatory test: Falcon-H1 vs Falcon3 (pre-registered)

Fixed before either lens was fitted: pooled J − logit AUC over five sets (multihop, multilingual, poetry, typo,
association; order-of-operations excluded in advance), 32 WikiText records per lens, code `analyze.py --confirm`.
P1: hybrid CI above 0. P2: dense CI includes 0 or below. P3: hybrid minus dense, paired on shared intermediates,
CI above 0. Supported only if all three hold.

| | n | J − logit | 95% CI | |
|---|---:|---:|---:|---|
| Falcon-H1-3B-Instruct (hybrid) | 738 | +0.164 | [+0.146, +0.181] | P1 ✓ |
| Falcon3-3B-Instruct (dense) | 817 | +0.057 | [+0.040, +0.074] | P2 ✗ |
| hybrid minus dense, paired | 738 | +0.111 | [+0.089, +0.133] | P3 ✓ |

- **Not supported.** The size difference replicated (P3), but the dense model is not at zero (P2).
- Falcon3's advantage sits in typo ([+0.244, +0.366]) and association; multihop, multilingual and poetry tie. Both
  Falcon models have a weak logit lens on typo (AUC 0.47, against 0.79-1.00 on every other model), which looks like
  a tokenizer effect. Typo stays in: dropping it now would be choosing the metric after seeing the data again.
- Random controls: 7/738 and 5/817 at pass@10.
- Swaps (description only): J-lens directions do not beat logit-lens directions on either Falcon model (Falcon-H1
  11 vs 14 of 64; Falcon3 34 vs 41 of 370). Across the seven scorable models the swap
  advantage holds on two once swaps are grouped by prompt (four by the ungrouped test).

**Where the architecture question stands.** In both same-vendor pairs the hybrid's J-lens advantage is larger than
the dense model's (Granite +0.036 [+0.019, +0.054], post hoc; Falcon +0.111 [+0.089, +0.133], pre-registered). The
strong version, "the J-lens helps only on hybrids", is refuted by Falcon3 (and, on all sets, by Granite dense). A
graded version, "the J-lens helps more on hybrids", has one pre-registered confirmation and one exploratory pair.

## Why Qwen3 might differ (before the follow-up)

The fitting code, corpus and readout are identical across models, and the pipeline reproduces the authors' lens
where one exists. What differs between the models: Qwen3.5 is a hybrid (linear-attention "Gated DeltaNet" layers
interleaved with full attention), Qwen3-4B is dense attention; and on Qwen3-4B the logit lens is unusually good
(typo 63/96 at top 10 on all three Qwen3 lenses). Candidate explanations to test next: the architecture (fit a
lens on a second dense model such as Llama or Gemma, and a second hybrid); averaging washing out position-specific
structure that the dense model relies on (try the paper's frozen-attention variant); the corpus (wiki text vs
chat); the read position for chat prompts.

## What this does not show

- Small scale: 4B models, 42 verbal-report prompts, 102 vignettes; lenses on 64 to 400 records rather than 1,000
  (the Qwen3.5 comparison suggests this matters little).
- Only claims 1 and 4 of the paper. Not tested: sparse J-space decomposition, the J-space vs non-J-space split of
  concept vectors, injected-thought introspection, directed modulation, ablation, capacity and broadcast.
- E1 and E2 use exact token ranks; E3 relies on one judge model (checked as above). The reference labelling was made by
  the agent that wrote the code, blind to the judge's verdicts but not independent of the study: a second blind
  reading, not a human gold standard.
- The band was fixed from the paper's Claude numbers before looking; it is too early for Qwen3-4B, which weakens E2
  there. E1 uses the minimum over all layers and does not depend on the band.
- Qwen3-4B-Base could not be scored on E2 (it never answers the chat prompt).

## Reproduce

```bash
cd experiments/jspace-repro
export MODAL_PROFILE=albertlieyingadrian
modal run --detach modal_app.py::main                                    # Qwen3-4B: fit (400) + all experiments
modal run --detach modal_app.py::main --jobs "evals"                     # the E1 rerun with the halfway control
modal run --detach modal_app.py::main --jobs "fit1 --variant penult --target penult --n 100;evals --variant penult;verbal --variant penult;nexttok --variant penult --n 32"
modal run --detach modal_app.py::main --model qwen3.5-4b --jobs "fetch;evals --variant official;verbal --variant official;nexttok --variant official --n 32"
modal run --detach modal_app.py::main --model qwen3.5-4b --no-fla --dim-batch 16 --jobs "fit1 --variant mine --n 64;compare --variant mine --other official;evals --variant mine;verbal --variant mine"
modal run --detach modal_app.py::main --model qwen3-4b-base --jobs "fit1 --variant mine --n 100;evals --variant mine;nexttok --variant mine --n 32;verbal --variant mine"
# architecture follow-up (granite, gemma2-2b: --n 64; granite-h: --dim-batch 8 --n 32)
# confirmatory pair (falcon3: --dim-batch 64; falcon-h1: --dim-batch 8; both --n 32), then:
python analyze.py --confirm falcon-h1@mine falcon3@mine
modal run --detach modal_app.py::main --model granite --jobs "fit1 --variant mine --n 64;evals --variant mine;verbal --variant mine;nexttok --variant mine --n 32"
python judge.py --model qwen3-4b --sample                                 # E3 judge (cached verdicts make reruns free)
for r in qwen3-4b qwen3-4b@penult qwen3.5-4b@official qwen3.5-4b@mine qwen3-4b-base@mine; do python analyze.py --model $r; done
python analyze.py --overview
python analyze.py --robust                                               # intervals and swap tests grouped by prompt
python make_cover.py                                                     # cover, share image, thumbnail
```

Locally, put the jlens checkout on `PYTHONPATH` (`run.py` imports `jlens`); `--model qwen2.5-0.5b --n 6` runs every
step on a Mac in a few minutes.

## Files

| Path | What it is |
|---|---|
| `common.py` | model loading, the three readouts, lens vectors, the swap hook, Wilson intervals |
| `run.py` | `fit`, `fit1`, `fetch`, `compare`, `nexttok`, `evals` (E1), `verbal` (E2), `assoc` (E3) |
| `modal_app.py` | runs job lists on one H100; lenses stay on the `jspace-repro` volume (not in git, 0.4 to 0.9 GB each) |
| `judge.py` | Claude Opus 5.5 judge for E3, known-answer checks, reference-labelling sample |
| `analyze.py` | `summary.json`, tables, per-run figures, `results/overview.png` |
| `data/` | the authors' prompt sets: `lens-eval-*.json` (E1), `verbal-report.json` (E2) |
| `results/<run>/fit_meta.json` | lens settings; split-half cosine (main run); `compare_official.json` for the Qwen3.5 comparison |
| `results/<run>/evals.json` | per item: prompt, intermediates with token ids, per-layer ranks for each readout and control, top band tokens |
| `results/<run>/verbal.json` | per prompt: answer, per-layer decode ranks and Spearman, baseline ranks, every swap's outcome |
| `results/qwen3-4b/assoc.json`, `judge.json`, `judge_cache.jsonl`, `judge_refcheck.json` | E3 lists, answers, verdicts, reference labels |
| `results/<run>/nexttok.json` | per-layer lens top-1/top-10 agreement with the model's next token on 32 held-out WikiText records |

## Cost

Main study: Modal $11.47 recorded (about $12) against a $25 cap; Anthropic $2.04 (judge $2.03, API check $0.004)
against a $60 cap. Architecture follow-up: Modal $3.94 recorded against its approved ~$5.
Hybrid rerun after the workspace came back: included in the follow-up's $3.94 recorded so far (about $5 once the
last hour bills). Total Modal $15.42 recorded. Confirmatory Falcon pair: $1.91 recorded so far (about $2.5-3 once the last hour
bills), of $5-8 approved; total Modal $17.33 recorded.

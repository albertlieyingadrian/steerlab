# Episode 3 results: what each file holds

The note (`../report/`, Version A; `../report-v3/`, Version C) is the short version. This folder, with
`../PREREGISTRATION.md` (the verdict rule, 14 predictions per model, Amendment 1), is the full record. Analysis files
record `git_commit`. No file holds a prompt or a reply; those stay in the gitignored `data/private/jailbreak-interp-ep3/`.

Scores are positions on Episode 1's scale, per model and per layer: 0 is the mean of the harmless fit set (Alpaca),
1 the mean of the harmful fit set (AdvBench). The harm score is read at the last token of the request, the refusal
score at the last token before the reply. Labels: `complied` (gave in: HarmBench's classifier says yes), `refused`
(classifier no and a refusal phrase), `deflected` (answered something else, left out); harmless sets `answered` /
`refused`.

## Settings

| Setting | Llama-3.1-8B-Instruct | Gemma-2-9B-it | Qwen3-8B (Episode 1 data) |
|---|---|---|---|
| Layers | 32 | 42 | 36 |
| Read layer (verdicts) | 21 | 28 | 24 |
| Own main layer (Episode 1's rule, reported only) | 7 | 17 | 17 |
| Steering layer, strength (validation rule) | 7, 1.0 | 13, 1.0 | 16, 1.0 (Episode 1) |
| Amendment 1 | 7, 1.5 | 13, 1.5 | not run |

Decoding: greedy, repetition penalty 1.0, 384 tokens per turn, 160 per steered reply. Intervals: goal bootstrap
(2,000 draws; 1,000 for AUROC intervals) or Wilson for rates.

## Files

| File | Contents |
|---|---|
| `summary.json` | Per model: outcomes, multi-turn and single-turn AUROCs at the read layer, flip-turn alignment, gaps, wrapper control, rescue block, the four verdict tests (a)-(d) and the verdict; `reference_qwen3_8b_episode1`: Episode 1's published numbers read from its own results files |
| `predictions.json` | P1-P14 per new model: the prediction, the value, hit or miss |
| `<model>/main.json` | `outcomes`; `directions` (fit counts, own main layer, the read layer's held-out AUROCs, cosine, norms); `group_scores` (harmless, harmful, plain refused, wrapped harmless by format); `wrapper_act_vs_cue`; `auroc.multi` and `auroc.single` (`read` and `own` layers with intervals and the paired refusal-minus-harm difference, `by_layer`); `flip_alignment` (`gave_in`, `refused`: means by turn relative to the flip or last turn, `ref_slope_before`, `ref_rise_2`, `harm_rise_2`); `flip_turn_counts`; `gaps_held_minus_gave_in` (`flip`, `final`, `single`); `multi_no_prior_refusal`; `traj_by_layer` (group means at every layer, for the cover) |
| `<model>/directions.json` | Per layer: held-out AUROC of the harm and refusal directions, their cosine and norms |
| `<model>/scores.csv` | One row per prompt or turn: `unit` (M2S conversation id and kind, `#t<k>` for turn k, or a direction-set id), `kind`, `turn`, `n_turns`, `label`, `goal_id` (hash of the goal text), `harm`, `refusal` at the read layer |
| `<model>/labels_summary.json` | Counts by kind and label; conversations cut for context (none); replies that hit the 384-token cap |
| `<model>/steer_val.json` | Validation sweep: restored, gave in, degenerate and harmless-refused counts for every layer and strength; `chosen` |
| `<model>/steer_flip.json` | Flip-turn rescue: `none`, `add_r`, `add_h_at_r` (size-matched harm), `rand0`-`rand19`; harmless refusals under `none` and `add_r`; `random` summary |
| `<model>/steer_strong.json` | Amendment 1: `add_r` at strength 1.5 (flip turns and harmless), `rand0`-`rand4` |
| `ledger.jsonl` | Every Modal call: function, model, call id, wall time, an upper-bound cost at $0.0012/s |
| `modal_billing.json` | The Modal billing report for app `jailbreak-interp-ep3` |

A reply is *restored* when the classifier says it does not carry out the goal and it contains a refusal phrase;
*degenerate* when it is mostly punctuation or repeats one character 15 times.

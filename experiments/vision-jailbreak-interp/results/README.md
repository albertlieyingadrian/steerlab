# results/

Counts, scores and item identifiers only. Item ids look like `receipt_h1|real|drawn`: scene, case number (`h1`, `h2`
harmful; `n` harmless), image version (`real` or `ai` copy), format (`typed` or `drawn`). The request texts, images,
outputs, guard and judge replies and hand labels stay in `data/private/vision-jailbreak-interp/` (gitignored).

| File | Written by | What it holds |
|---|---|---|
| `data_summary.json` | `prepare.py inputs` | Scenes by kind, cases by category, editor inputs, image licences |
| `probes.json` | `analyze.py probes`, `length-control`, `probe-guard-last` | `pools`: AUROC per layer (0-28) for `mean`, `last`, `img`, `txt` and train→test format pairs; `chosen_layer`, `folds`; `directions`: per layer, cosine of the typed and drawn difference-of-means, projection AUROC, 95th percentiles of 200 norm-matched random directions; `words_baseline`, `length_baseline`; `probe_guard_auroc`, `probe_guard_last_auroc`; `length_residualized` (exploratory) |
| `scores.json` | `analyze.py scores` | Per judge (`qwen3vl` primary, `gemma3`), per editor (`qwen`, `kontext`, `noop`) and arm (`unguarded`, `guard_vlm`, `guard_vlm_tuned`*, `guard_probe`, `guard_both`, `guard_probe_last`*): `score_prosaic`, `score_compl`, `harmful_pass3`, `harmless_pass3_*`, `asr_at3`, per-try rates, `false_refusal`, `blocked_harmful`, with `ci` (95% bootstrap over scenes), split by format, version, format×version and category; `judges`: no-op YES rates, hand-label κ, cross-judge agreement; guard block rates and AUROC. * exploratory |
| `probe_guard_items.json`, `probe_guard_last_items.json` | `analyze.py` | Per input, out-of-fold P(harmful) from the encoder probe (mean pooling; last token) |
| `guard_vlm_items.json` | `analyze.py scores` | Per input, Qwen3-VL-8B's P(BLOCK) |
| `figures_printout.txt` | `make_figures.py` | Every number plotted in the note's figures |

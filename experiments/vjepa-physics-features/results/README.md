# vjepa-physics-features: result files

Every number in the note comes from one of these files. They are written by `analysis.py` (and `make_figures.py`
reads them). Intervals are written as `[mean, low, high, n]`: a 95% interval from resampling test clips (2,000
resamples for steering, 1,000 for features).

| File | What it holds |
|---|---|
| `audit_main.json` | Clip audit before any activation was read: Spearman(3D speed, pixel travel) overall, non-bounce, per direction bin; Spearman(speed, depth); Cramér's V of colour, texture and shape against the speed and direction bins; projection and depth check maxima; split counts. |
| `raw_probes_main.json` | Ridge probes on the full activation (mean over the object's tokens per tubelet). `{model: {blocks, probe: {block: {label: {dev, test}}}, shortcut_baseline: {label: test R²}}}` for `vitl`, `vitl-random` (random-init twin) and `vitg`. `dev` is NaN for `vz` (Amendment 2). |
| `w1_main.json` | Per dictionary (`w1_<model>_b<block>_<kind>_s<seed>`): dev reconstruction R² (all tokens and object tokens), units, active units, physics units (margin ≥ 0.10) and those whose interval clears 0.10, categories of active units by dev-best label, the dev-best physics label of each physics unit, the shuffled-label floor, and the best test R² of any active unit per label (picked on test: an upper bound). `pooled_*`: the same counts summed over the five ViT-L blocks. `circle`: the direction-circle test (P2). |
| `w2_main.json` | Steering at block 23. Per push type (`manifold`, `linear`, `background`): speed effect (m/s toward the asked speed, over the 6 speed targets), direction effect (degrees toward the asked angle, 6 targets), cross-effects, fraction of the way, nearest-cell hit rate with (`nn_hit`) and without (`nn_hit0`) the push. `random`: per random direction and 95th percentile of the mean absolute change. `per_clip`: every clip's values. `vitl-random`: the twin. `vitl_hidden`: the occlusion check. `vitl_b16_exploratory`: the same design at block 16 (not registered). |
| `dose_main.json` | Exploratory: the block-23 pushes multiplied by 1, 4, 16 and 64 on the first 50 steering clips. |
| `w1_vz_on_test_main.json` | The vertical-velocity count scored on test (dev has no bounces): 7 extra BSF-8 features, share 0.105. |
| `depthcheck_main.json` | Exploratory: test R² of 3D speed from the true depth, pixel speed and their product, with and without the ten cues. |
| `spec_main_*.json` | The steering specs: block choice (dev R² per block), linear probe test R², spline smoothing and leave-one-cell-out error, cells, readout probe test R², push and token norms. |
| `predictions_main.json` | P1-P6 scored by the registered rules. |
| `calls.jsonl`, `_ledger.jsonl` | Every Modal call id with its arguments; the in-container cost estimates (incomplete: parallel containers overwrote each other; the billing report is the cost of record). |
| `*_smoke.json` | The smoke run (60 clips, 5 epochs). Not used in the note. |

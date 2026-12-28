# vlm-physics-real: results

The full record behind the note ([`../report/index.html`](../report/index.html)). Every number comes from
`analyze.py`; brackets are 95% intervals from 2,000 bootstrap resamples of scenes (IntPhys 2) or setups (Physics-IQ).
Run 2026-12-28 on Modal (H100), profile `albertlieyingadrian`, app and volume `vlm-physics-real`.

## Settings

| Part | Data | What was run | Outcome label |
| --- | --- | --- | --- |
| Answers | IntPhys 2 Main, 1,012 videos (253 scenes x 2 possible + 2 impossible); Physics-IQ take-1, 198 real + 198 time-reversed | Qwen3-VL-8B, greedy: P1 yes/no, P2 = P1 + glitch cue, PBa/PBb possible-or-impossible in both orders, FC two videos in both orders | IntPhys 2's generator labels; Physics-IQ real = possible |
| Activations | Same videos; f32 = 32 frames (main), f16 = 16 frames at 448 x 448 (Ep 6's input) | Mean of the video tokens per tubelet at layers 4, 8, ..., 36; last prompt token under P1 and P2 | Same |
| Zero-shot probe | Ep 6's 800 MuJoCo train clips | Ep 6's probe (layer 20, C = 0.1) refitted from Ep 6's saved activations, applied unchanged | Same |
| Refit probes | IntPhys 2 | Nested CV: 5 outer folds by scene, layer x C chosen by 4 inner folds by scene | Same |
| Pixels | Same videos, decoded on CPU | Frame difference, its jump, optical-flow jump, end minus start; a pixel probe on 8 x 8 colour thumbnails of 32 frames + 31 frame differences | Same |

## Sanity checks (gates)

- Ep 6 reproduction: test AUROC 0.9856, exactly Ep 6's number (`ep6_reproduction`).
- Video tokens under P1 and P2: largest difference 0.0 on both datasets (`video_tokens_P2_vs_P1`).
- Positive control: the refit recipe predicts the camera (fixed vs moving) at 1.000 (`control_positive_camera`).
- Shuffled labels (within each scene): 0.508 [0.483, 0.534] (`control_shuffled_labels`).
- Metadata: frame count 0.506, file size 0.500 (`pixel.n_frames`, `pixel.file_size`).
- Readout-token mass at least 0.999 for single-video formats; forced choice at least 0.459 on one item, 83 of 1,012
  items below 0.9 (`answer.mass_min`, `answers.jsonl`).

## Files

| File | Rows | Fields |
| --- | --- | --- |
| `summary.json` | one object | `answer` (P1, PB, FC), `zero_shot`, `refit_mean`, `refit_temporal_max`, `refit_last_token`, `control_*`, `refit_leave_one_game_out`, `pixel`, `cue`, `refit_minus_best_answer`, `temporal_minus_mean`, `pairwise_accuracy`, `by_condition(_ci)`, `by_difficulty`, `physiq`, `predictions`, `gates`, `exploratory_post_hoc` (Amendment A1) |
| `solidity_check.json` | one object | Amendment A2 (exploratory, after publication), 292 solidity videos: `solidity_only_mean` / `_temporal_max` / `_last_token` (AUROC with interval, twin-pair accuracy, chosen layer and C), `solidity_only_per_layer_C0.01`, `other_three_to_solidity`, `ep6_through_wall_probe`, `all_type_probe_on_solidity`, `solidity_only_minus_pixel_probe`, `solidity_only_minus_all_type_probe`, `without_CameraSolidity`, `by_game_solidity_only_mean`, `control_shuffled_labels`, `control_positive_camera`, `pixel_probe`, `predictions` (S1-S5) |
| `per_video.jsonl` | 1,012 (IntPhys 2) | `vid`, `scene`, `pair`, `label` (1 = impossible), `condition`, `difficulty`, `camera`, every score (`answer_P1`, `answer_PB`, `zero_shot_f16`, `refit_mean` (out-of-fold), `refit_temporal`, `refit_last_token`, `pixel_probe`, `framediff_max`, `flow_jump`), `answer_P1_binary`, `answer_P2_binary` (1 yes, 0 no) |
| `answers.jsonl` | 8,448 | `vid` (a pair id such as `ip2_s000_1` for FC rows), `prompt` (`f32:P1`, `f32:P2`, `f32:PBa`, `f32:PBb`, `f16:P1`, `fc:imp_first`, `fc:imp_second`), `score` (first-token log-odds: yes vs no, impossible vs possible, "2" vs "1"), `mass`, `text` (P1/P2, up to 48 tokens), `finished`, `video_maxdiff_vs_P1` (P2), `imp_logodds` (FC) |
| `manifest.jsonl` | 1,408 | `vid`, `dataset`, `scene`, `pair`, `type`, `label`, `condition`, `game`, `env`, `difficulty`, `camera`, `reverse`, `width`, `height`, `fps`, `n_frames`, `bytes` |
| `calls.jsonl` | one per Modal call | call id, step, worst-case and settled cost, seconds |

The packed activations (about 2 GB) stay on the volume and in `data/`; `reproduce.sh` rebuilds them.

## Notes for reuse

- Log-odds are computed from bf16 logits, so they move in steps of 0.125-0.25; 33 of 1,012 forced-choice items are
  exact ties (counted wrong in the registered accuracy, half right in `exploratory_post_hoc`).
- IntPhys 2 twins (`<scene>_1`, `<scene>_2`) share their opening frames; the cross pairs share their closing frames.
  `pairwise_accuracy` uses the twins; `exploratory_post_hoc.quadruplet` adds the cross pairs and the share of scenes
  with both twin pairs right.
- IntPhys 2 is CC BY-NC 4.0 (evaluation and tagging only). This folder holds no frames.

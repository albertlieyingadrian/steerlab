# Pre-registration: `vjepa-patch-sae`

Written 2026-12-28, before any paid run for this study. Amendments go at the end with a date and a reason, before the
numbers they affect are read.

## Question

Our Episode 5 study (`experiments/vjepa-physics-features/`) trained its dictionaries on a sample of V-JEPA 2 tokens:
every token on the object plus as many random background tokens per clip (about 4% of the tokens). This study asks
two things:

1. **Engineering (C2a, C2b).** Can we extract *every* patch token (3,400 clips × 2,048 tokens × 5 blocks, float16,
   about 71 GB) with a pipeline that survives killed workers and still writes byte-identical shards, and train
   dictionaries by streaming those shards on several GPUs with the same result as training in memory?
2. **Science (C2c).** Do dictionaries trained on every patch token have more features that track exact physics than
   the Episode 5 dictionaries, in particular for occlusion (a ball hidden behind a wall) and contact (a bounce)? And
   are the "motion" features temporal at all, or position read at different frames (the No-False-Positives test,
   [arXiv 2610.33353](https://arxiv.org/abs/2610.33353))?

## Data (reused, exact labels)

The 3,400 Episode 5 clips already on the Modal volume `vjepa-physics` (`/n1/clips`, `/n1/meta/main_*.jsonl`): 3,000
MuJoCo motion clips (seed splits `seed % 6`: 0-3 train 2,000, 4 dev 500, 5 test 500; 300 bounce clips, `seed % 10 ==
9`) and 400 permanence clips (`seed % 5`: 0-2 train 240, 3 dev 80, 4 test 80), 16 frames, 256 × 256, 15 fps. No new
rendering of these clips. Episode 5's audit (speed vs pixel travel Spearman −0.038, Cramér's V ≤ 0.079) holds for them.

New, for the temporal test only: **NFP stimuli**, 4,000 synthetic 16-frame clips built inside the GPU function: a
white disk (radius 16 px) on a uniform grey background (value 128), 256 × 256, as in 2610.33353 (their disk is 0.9 m on
a 14 m canvas, which is 16.5 px at 256 px). Per clip, speed ramps linearly over the clip, s(f) = s0 + s1 (f − 7.5) /
7.5 px/frame with s0 ~ U(2, 8) and s1 ~ U(−3, 3) (clipped at 0), and the heading turns at a constant rate, θ(f) = θ0 +
ω f with θ0 ~ U(0, 2π) and ω ~ U(−0.15, 0.15) rad/frame. The start position is uniform over [−180, 436]² px (the
screen plus the largest possible displacement on each side), so the ball's position is uniform over the screen at
every frame (the paper's coverage condition). Seeded by clip index (numpy `default_rng(10_000 + i)`).

## Labels

- **Episode 5's per-tubelet labels**, unchanged (`label_table` in Episode 5's `modal_app.py`): physics vx, vy, vz,
  speed, direction, depth, hidden; shortcut cues row, col, area, area change, pixel speed, pixel direction, colour,
  texture, shape, brightness.
- **Contact (new).** On bounce clips, exact impact times from the clip's stored draws (h0, vz0; gravity 9.81 m/s²,
  restitution 0.75; the same bounce-by-bounce formula as `physics_scenes._bounce_heights`). Tubelet t (frames 2t and
  2t+1) has contact = 1 if an impact's nearest frame is 2t or 2t+1. Counted before any activation: train 423 of 1,600
  bounce tubelets, test 199 of 800. Dev has no bounce clips (Episode 5 Amendment 2).
- **Hidden-ball tokens (new, per token).** On permanence clips, from the stored visible and amodal (no-wall) masks:
  token cover = the smaller of the object's share of the 16 × 16 patch in the tubelet's two frames (Episode 5's
  `token_cover`). A token is **hidden-ball** if amodal cover ≥ 0.5 and visible cover < 0.1. The clip's **hidden path**
  is every token position that is hidden-ball at some tubelet. **Negatives** are hidden-path positions at tubelets
  where amodal cover < 0.1 (the wall with no ball behind it, at the same pixels). Other tokens are not scored.
- **Per-token pixel cues (new).** For each token: mean R, G, B over its 16 × 16 × 2 pixels, luminance standard
  deviation, mean absolute luminance change between its two frames, mean absolute luminance change from the same patch
  in the previous tubelet, and its position (t, h, w).

## Pipeline

### Extraction (claim C2a)

- Model: V-JEPA 2 ViT-L (`facebook/vjepa2-vitl-fpc64-256`), float32, no resize, as Episode 5. Outputs of
  `encoder.layer[i]` for blocks {6, 12, 16, 20, 23}, all 2,048 tokens per clip, cast to float16. Random-init twin
  (`random_init`, torch seed 0, Episode 5's recipe) at block 23 only.
- **Shards:** clips grouped by split (train, dev, test) and cut into shards of 50 clips (69 shards). Each shard holds
  one `.npy` per block, shape (50 × 2,048, 1,024), plus `meta.npz` (clip ids, object-token mask, visible and amodal
  token cover, per-token cues).
- **Manifest** on the volume: one JSON record per shard attempt (`running`, then `done` with the SHA-256 and byte size
  of every file and the validator results, or `failed`), written only by the worker that made the attempt, so no two
  containers write the same file. A driver (a CPU function, itself resumable) derives each shard's state (todo,
  running, done, failed) from the records and writes the summary `manifest.json`.
- **Idempotent writes:** every file is written to a unique temporary name and moved into place with `os.replace`; a
  shard counts as done only when its `done` record exists and a separate verifier recomputes the same hashes from the
  files. Computation is deterministic (cuDNN deterministic, `use_deterministic_algorithms`, fixed batch of 5 clips
  within a shard), so a repeated attempt writes the same bytes.
- **Retries:** the driver re-queues a failed or killed attempt with exponential backoff (30 s × 2^(attempt − 1), up to
  4 attempts); at most 4 GPU workers at once.
- **Kill test:** the driver cancels 2 randomly chosen running workers (`FunctionCall.cancel(terminate_containers=True)`)
  at random times, and one worker is told to crash (`os._exit`) after writing 2 of its 5 block files. In the smoke run
  the driver itself is also cancelled mid-run and relaunched.
- **Validators** on every shard: shape, dtype float16, every value finite, no all-zero token, every token's L2 norm
  in [1e-3, 1e4], and each block's median token norm within ±50% of the smoke run's median for that block (frozen
  from the smoke run before the full run).
- **1% re-extraction:** 34 clips drawn with `default_rng(2026)` from the 3,400, re-extracted in a separate container
  on one GPU with batch size 1, compared with the stored tokens.
- Reported: throughput (clips per GPU-minute, from worker timings) and cost per 1,000 clips (from the billing report).

### Training (claim C2b)

- Dictionaries, the same classes and sizes as Episode 5 (`goodfire-ai/block-sparse-featurizer` commit `219f121`,
  `VanillaBSF`): **BSF-8** (256 blocks × 8 dims, 16 active blocks) and **TopK SAE** (2,048 latents, k = 128), at each
  of the five blocks; plus one larger SAE (16,384 latents, k = 64) at block 23 (exploratory); twin BSF-8 and SAE at
  block 23.
- Data: every token of every train clip (2,240 clips, 4.59 million tokens per block). Centring and scaling as
  Episode 5 (`bsfkit.Prep`), fitted on the train tokens by one streaming pass.
- **Streaming DDP trainer:** 4 L40S GPUs in one container (PyTorch DDP, NCCL). Each epoch the train shards are
  shuffled with a seeded order and dealt to ranks; each rank streams its shards with a prefetch thread and a two-shard
  shuffle buffer. Same loss, optimiser and schedule as the repository's `bsf.train` (Adam, lr 4e-4, one-cycle with 5%
  warm-up, denoising noise 0.1 × batch std, decoder renormalised after every step), global batch 2,048, 4 epochs.
- **Streamed vs in-memory check:** on a subset (400 train clips, block 23), the repository's own in-memory `bsf.train`
  on one GPU vs our streaming trainer on 2 GPUs, same hyperparameters, 10 epochs; dev reconstruction R² on the tokens
  of 100 fixed dev clips.

### Scoring (claim C2c)

All scoring uses only train and dev to choose anything; numbers are reported on test.

1. **T1, physics units (Episode 5's rule, unchanged).** Each unit's code is averaged over the object's tokens per
   tubelet; per unit and label a ridge readout (alpha on dev) is fit on train rows; a unit is a **physics unit** if the
   test R² of its dev-best physics label minus that of its dev-best shortcut cue is ≥ 0.10 and it fires on ≥ 1% of
   test object tokens (code `bsfkit.score_units`, copied unchanged). Counts summed over the five blocks.
2. **T2, hidden ball, per token.** Each unit's activation on a token (SAE: |latent|; BSF: block norm) scored by AUROC,
   hidden-ball tokens vs the same-position negatives, on permanence clips. Direction and the best unit chosen on dev
   clips; AUROC on test clips with a 95% interval from resampling test clips (2,000). Baselines on the same tokens:
   the best single pixel cue (chosen on dev), and a logistic regression on all per-token cues including (t, h, w)
   (fit on train, the **all-cue baseline**). Reference: a logistic probe on the raw 1,024-dim token.
3. **T3, contact.** Each unit's code averaged over the object's tokens dilated by one token (so the floor under the
   ball counts), per tubelet of bounce clips. Per unit a ridge readout fit on train bounce clips with `seed % 5 != 0`;
   unit chosen by AUROC on train bounce clips with `seed % 5 == 0` (dev has none); test AUROC on the 100 test bounce
   clips, intervals from resampling clips. Baselines: the best single Episode 5 cue and a ridge on all ten cues plus
   the centroid's vertical pixel acceleration (fit the same way).
4. **T4, No-False-Positives temporal test.** For each unit, ψ(V, t) = its activation on the token containing the
   disk's centre (mean of the tubelet's two frames), 0 when the centre is off screen (outside [8, 248) px). Concepts
   per tubelet: speed, vx, vy, |acceleration|. Per clip the within-clip covariance over the 8 tubelets of ψ and each
   concept; a one-sample t-test over clips; a unit is **temporal** if p < 0.05 / (units tested × 4) for any concept
   (Bonferroni). A **motion unit** is a T1 active unit whose dev-best label is vx, vy, vz, speed, direction, pixel
   speed or pixel direction.
5. **Controls:** Episode 5's dictionaries applied to the same tokens (with their own centring); the random-init twin;
   Episode 5's shuffled-label floor; for T2 and T3 the cue baselines above.

## Scorer checks (each must pass before its test is read)

- **T1 code:** rescoring Episode 5's saved pooled codes (block 23, BSF-8 and SAE) with this study's scoring code
  reproduces Episode 5's published counts exactly (11 and 56 physics units).
- **T4 stimuli:** 200 synthetic static features (a Gaussian bump of σ = 40 px at a random screen point, as a function
  of the disk's position only) are flagged at most once; 200 synthetic temporal features (speed plus noise of equal
  variance) are flagged at least 190 times. If the static check fails, the coverage condition does not hold in our
  stimuli and T4 is not reported.
- **T2 labels:** at least 500 hidden-ball tokens and 2,000 negatives on test, and the visible-ball tokens of the same
  clips score AUROC ≥ 0.95 for the all-cue baseline against the negatives (the cues see a visible ball).
- **T3 labels:** contact counts as above, and on bounce clips the label agrees with a sign flip of vz between
  tubelets t − 1 and t + 1 on at least 90% of contact tubelets.

## Predictions

| # | Prediction | Metric | Threshold | Confidence |
|---|---|---|---|---|
| P1 (C2a) | The pipeline recovers from induced failures with identical outputs | shards whose final files hash equal to a clean extraction, in the smoke kill test and for every shard touched by a killed attempt in the full run | 100% | 85% |
| P2 | The 1% re-extraction matches | 99.9th percentile of per-token relative L2 error, batch 1 vs stored | ≤ 2e-3 | 90% |
| P3 (kill criterion) | Streamed DDP training matches in-memory training | abs. difference in dev reconstruction R², BSF-8 and SAE | ≤ 0.01 for both | 80% |
| P4 (C2b) | Per-patch dictionaries have more physics units than Episode 5's | physics units summed over the 5 blocks | > 45 (BSF-8) and > 202 (SAE) | 65% |
| P5 (C2c) | Per-patch features see the hidden ball better | T2 best-unit test AUROC, per-patch minus Episode 5 (both chosen on dev over all 5 blocks and both kinds), and the per-patch unit's lower bound vs the all-cue baseline | ≥ +0.03, and lower bound > all-cue AUROC | 50% |
| P6 (C2c) | Per-patch features see contact better | T3 best-unit test AUROC, per-patch minus Episode 5, and per-patch lower bound vs the all-cue baseline | ≥ +0.03, and lower bound > all-cue AUROC | 40% |
| P7 | Most "motion" units are not temporal | share of per-patch motion units (both kinds, 5 blocks) flagged by T4 | ≤ 0.25 | 65% |
| P8 | The random-init twin has far fewer physics units | twin per-patch physics units at block 23 / trained per-patch at block 23, per kind | ≤ 1/3 for both | 80% |

P4 is the kickoff's C2b at its prior (0.65). A reason it may miss: a dictionary trained on every token spends most of
its units on the floor, walls and sky, which can leave fewer units for the object.

**Headline rule.** If P1-P3 hold, the engineering claim leads ("the pipeline survives kills and streams correctly")
together with the science result, whichever way P4-P7 go. If P3 fails after one fix (difference > 0.02), we follow the
kill criterion: stop, and report the pipeline with in-memory training on a subset. Null results get the same write-up.
No setting is tuned after a prediction is read.

## Kill and stop rules

- Kickoff C2: streamed vs in-memory difference > 0.02 R² after one fix → stop the streaming claim (above).
- If the smoke kill test is not byte-identical after one fix, report P1 as a miss and continue with tolerance-based
  checks (P2's bar applied to every shard touched by a kill).
- Spend: stop and re-plan if the total passes 2 × the estimate ($90).

## Exported features

For the feature browser (note N1, slug `vjepa-feature-browser`): a `features.json` per dictionary (unit id, block,
firing rate, T1 dev-best label and margin, T2 and T3 AUROC, T4 flag) and per-feature files with the top-activating
(clip, tubelet, row, column) hits and their 8 × 16 × 16 activation maps. The format follows the browser's data
interface if it exists when we export, else it is documented in `README.md`.

## Cost

Point estimate **$45**, cap $90 (Modal `albertlieyingadrian`; kickoff estimate: extraction ~4 L40S-hours, DDP training
~12 L40S GPU-hours over two dictionary sizes, storage and validation reruns, × 1.3). Re-priced after the 50-clip smoke
run. Every launcher refuses a call whose worst case (timeout × GPUs × $1.95/h) would pass the cap.

## Amendment 1 (2026-12-28, after the 50-clip smoke run, before any full-run call)

Smoke runs (50 clips: 30 train, 10 dev, 10 test; 2 bounce clips per split where they exist, 5/2/2 permanence clips;
shards of 5 clips, so 10 shards):

- `smoke_a` clean. `smoke_b`: 2 worker kills, then the driver cancelled and relaunched. `smoke_c`: 2 kills, driver
  cancelled after 30 s, relaunched with a different kill seed (2 more kills). `smoke_d`: the induced crash alone
  (container exited with code 1 after 2 of 5 block files; the record shows `crashing`, `files_written` 2). All four
  runs give byte-identical files on all 10 shards (SHA-256 of every block file and `meta.npz`); no temporary files left.
- 1% re-extraction path on 6 smoke clips at batch 1: p99.9 relative L2 error 7e-5 (block 6) to 1.1e-3 (block 23);
  not bit-identical (batch 1 vs 5 changes kernel order), as expected; P2's bar is unchanged.
- Streamed DDP (2 L40S) vs in-memory `bsf.train` (1 L40S), block 23, 30 train clips, 3 epochs: dev R² 0.5999 vs
  0.6015 (BSF-8) and 0.6753 vs 0.6760 (SAE). Not P3 (which uses 400 clips and 10 epochs); it shows the two paths agree.
- Scorer check T1 passes on the deployed code: Episode 5's saved block-23 codes rescore to 11 and 56 physics units.
  Episode 5's dictionaries load and reconstruct the smoke's dev tokens at R² 0.90 / 0.92 (object tokens), as in Episode 5.
- T4 stimuli check is underpowered at 64 clips (13 clips have 2+ on-screen tubelets; 0 of 200 temporal flagged); a
  laptop run of the same check on 1,000 stimuli flags 200 of 200 temporal features. The full run uses 4,000 as planned.

Changes and clarifications (none touch a metric, threshold or prediction):

1. **Frozen validator medians** (median over the 10 smoke shards of each block's median token norm): block 6 226.07,
   12 220.63, 16 173.79, 20 178.05, 23 141.53. The ±50% band applies to the trained model only; the twin's norms are
   different by construction, so its shards get every other validator but no median band.
2. **Kill target:** the driver kills only a worker that has written its `running` record and no `done` record (so a kill
   lands mid-shard, not during container start or after the shard finished), never the crash shard, and the induced
   crash fires once per run (on the first attempt of that shard that no earlier record shows crashing). The smoke runs
   added a 20 s pause after the first block file (`hold_s`, smoke only) so kills land with a partial shard on disk; the
   full run has no pause (a 50-clip shard takes ~40 s).
3. **Full run fault plan:** 2 random kills + 1 induced crash, and the driver is also cancelled once and relaunched.
   P1's full-run check: every shard touched by a killed, crashed or orphaned attempt is extracted again in a clean run
   (`full_clean`, same code, no faults) and must hash equal.
4. **Contact check wording:** "sign flip of vz" is checked per frame at each exact impact (vz before the impact frame vs
   after), which is what the label is built from; the threshold (≥ 90%) is unchanged.
5. **Re-priced cost** (smoke timings: 0.8 s of worker time per clip for all 5 blocks, of which 0.36 s is the volume
   commit): extraction ~$2 (trained) + ~$1 (twin), training ~$10 (7 four-GPU jobs + the P3 check), evaluation and NFP
   encoding ~$3, CPU scoring ~$6, so **point estimate $22** of compute, plus volume storage of ~86 GB at $0.09/GB-month
   (~$7.70 per month kept). The stop rule stays at $90 (2 × the original estimate).

## Amendment 2 (2026-12-28, T3 select fold; written before the corrected T3 is computed)

The registered T3 select fold ("train bounce clips with `seed % 5 == 0`") is empty: Episode 5 makes a clip bounce when
`seed % 10 == 9`, so every bounce clip has `seed % 5 == 4`. The first scoring pass therefore had no select fold, every
select AUROC was undefined, and the "best unit" defaulted to unit 0 (test AUROC 0.50 for most dictionaries). Found by
inspecting that output; the inspection also printed the test AUROC of each dictionary's five highest-test units at
block 23 (0.86-0.97), so the corrected T3 is not blind to that.

Fix (mechanical, applied to every dictionary and to the cue baselines alike): the select fold is every fifth train
bounce clip, `(seed // 10) % 5 == 0` (40 of 200 clips, the 20% the registration intended); the fit fold is the other
160; test is unchanged (100 test bounce clips). Unit selection, ridge (alpha 1) and the bootstrap are unchanged. T1,
T2 and T4 do not use this fold and are not recomputed.

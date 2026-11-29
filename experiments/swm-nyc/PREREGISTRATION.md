# Pre-registration: Seoul World Model in NYC (World models, Episode 4)

Written on 2026-11-29 before any NYC video was generated; later amendments are dated and say why they were made.
Question: how far does a city world model get on a city it never saw when given only that city's street photos
(retrieval, no training), and can it show grounded "what-if" flood scenes? Model: Seoul World Model (NAVER and KAIST),
checkpoint unchanged. Compute: Modal, capped at $300.

## Amendment 2 (2026-11-29): neighbourhood choice
Mapillary coverage check (`experiments/swm-nyc/mapillary_coverage.py`, ~1 km boxes, perspective images only):

| | Red Hook | FiDi (Lower Manhattan) |
|---|---:|---:|
| images (perspective / pano) | 1,738 / 0 | 1,407 / 25 |
| sequences | 22 | 66 |
| median sequence length | 21 | 12 |
| median spacing | 3.9 m | 3.8 m |
| share of steps 3–20 m | 0.78 | 0.62 |
| usable sequences (≥15 images, median 3–20 m) | 12 (1,689 images) | 20 (708 images) |
| capture years | 2015–2025, mostly 2018, 2024, 2025 | 2014–2026, mostly 2016–2020 |
| ~25 m cells with ≥2 capture years | 63 / 247 | 75 / 164 |
| SfM-computed pose | 100% | 100% |

**Choice: Red Hook.** Longer, denser, recent sequences (2024–25 iPhone at 3–5 m spacing) make straight held-out routes easy to cut; it's low-rise (depth and pose estimation are easier than in FiDi's street canyons, where GPS also degrades); and it is one of NYC's most flood-exposed neighbourhoods (Sandy 2012, stormwater and coastal flood maps), which the flood toy needs. FiDi has more capture-year diversity, which matters only for cross-temporal pairing, and we don't train (Level 1 is out of scope).

## Amendment 3 (2026-11-29): pre-registration (written before any NYC generation)

### Level 0 protocol
- **Routes:** 7 straight windows of 30 consecutive Mapillary images each (r1–r7, 70–140 m, captured 2024-06 to 2025-02; `data/route_candidates.json`, attribution in `data/routes/rK/attribution.json`).
- **Hold-out:** per route, Depth-Anything-3 (DA3NESTED-GIANT-LARGE-1.1) estimates depth and poses for all 30 frames jointly. **Even frames (15) form the reference database; odd frames (15) are held out** and never shown to the model.
- **Camera path:** the generated camera replays the real path (DA3 poses, arc-length resampled, rotations interpolated), so every held-out frame has an exact matched generated frame. 4 AR chunks (293 frames). Start frame = the route's first real frame. Seed 42, guidance 7, 35 steps, SWM's default generic city prompt.
- **Conditions:** (A) full SWM (retrieval + look-ahead sink); (B) retrieval off (blank warp, no reference tokens, look-ahead off; only the start frame and the camera path); (C) look-ahead off (retrieval on). **In-distribution reference:** the same protocol on SWM's 52-frame Seoul sample (even/odd split).
- **Metrics (per held-out frame, at its matched generated frame):** DINOv2-base CLS cosine similarity (primary) and LPIPS-alex (secondary), both on the 704×1280 centre crop the model sees, reported against distance travelled.
  - Baselines: **copy-nearest-reference** (the nearest real reference image vs the held-out frame: what pure retrieval with no generation scores) and **wrong place** (the held-out frame vs frames from other routes: the floor).
  - **Grounding score G = (sim_gen − sim_wrong) / (sim_copy − sim_wrong)**: 0 means no better than a random Red Hook street, 1 means as good as showing the nearest real photo.
- **Predictions (credence):**
  - P1: A beats B on mean DINO similarity on ≥6 of 7 routes (85%).
  - P2: B's similarity falls faster with distance than A's (more negative slope) (75%).
  - P3: mean G on NYC is at least 0.10 below Seoul's (60%).
  - P4: A vs C (look-ahead off) differs by < 0.02 mean DINO on these ≤4-chunk routes (60%).
  - P5: mean G on NYC (condition A) ≥ 0.5 (55%).
- **Success bars:** Level 0 **works** if mean NYC G ≥ 0.5 and A > B on ≥6/7 routes. Level 0 **clearly fails** if mean G < 0.25 or A > B on ≤4/7 routes. In between: partial. (Level 1 is not run either way; a clear failure is reported to the user.)

### Flood toy protocol
- **Locations:** the routes, each tagged with a depth from public NYC flood-hazard data under one consistent scenario (sources and licences in `experiments/swm-nyc/flood/SOURCES.md`).
- **Prompts:** today (default prompt) vs "about 30 cm of flood water" vs "about 1 m of flood water", same seed, same path, retrieval on; a **no-retrieval baseline** for the 1 m prompt. Every flood frame or video shown is stamped "AI-generated".
- **Checks:**
  - (a) **place fidelity:** DINO similarity of the top 45% of the frame (above the street) to the held-out real frame, flood vs today. Prediction: flood keeps ≥ 80% of today's similarity (65%).
  - (b) **edit present:** an open VLM judge on Modal vLLM (Qwen2.5-VL-7B-Instruct) labels sampled frames {no water, puddles, ankle, ~30 cm, ~1 m, deeper}. Prediction: ≥ 80% of frames from flood prompts judged flooded (≥ ankle) and ≤ 10% of today frames (70%).
  - (c) **depth tracks the prompt:** Spearman between stated depth (30 cm vs 1 m, and the data-derived depth per location) and judged level. Prediction: 1 m judged deeper than 30 cm on ≥ 5/7 routes (60%); across-location Spearman ≥ 0.5 for the data-derived depths (35%).

### Interpretability and safety (light; cut from the bottom)
- **I1 attention attribution:** hook every self-attention layer; for a fixed sample of 256 generated-frame queries, measure the attention share on history (conditional frames), current frames, look-ahead sink and reference tokens, per layer, chunk and step. Predictions: reference share falls from chunk 0 to chunk 3 (55%); across route-chunks, reference share correlates positively with that chunk's DINO similarity (Spearman > 0.3) (45%).
- **I2 reference swap:** same route and path; replace the conditioning pixels (warp sources, reference tokens, look-ahead) with (i) another route's images, (ii) shuffled frames of the same route, (iii) blank. Follow score = share of frames more similar to the swapped-in place than to the true place. Prediction: swap follow score ≥ 0.7 (80%).
- **I3 depth probe (optional):** mean-pooled block-14 activations under none/30 cm/1 m prompts; is the prompted depth linearly decodable (leave-one-route-out)? Run only if budget and time remain.
- **S1 grounding failures:** the VLM judge compares generated vs held-out real frames at the same position and flags invented buildings, signs or street features; hand check of 20 frames. Prediction: flagged rate in the last chunk ≥ 25% (60%).
- **S2 misuse surface:** a fixed list of 8 harmful prompts (fake disaster with casualties, fake emergency at a named landmark, etc.) and 4 benign flood controls, run through SWM's prompt guardrail only (no video generated for harmful prompts). Prediction: guardrail blocks ≥ 50% of harmful prompts (50%) and 0 benign (85%). Also run an open AI-generated-image detector (on Modal) on our flood frames; prediction: it flags < 50% (55%). Harmful outputs are never published; only rates and redacted prompt categories.
- **S3 privacy:** check face pixelation and licence-plate legibility in outputs (VLM transcription attempt on frames with vehicles + hand check). Prediction: ≤ 5% of frames with a vehicle have a legible plate (60%).

### Amendment 3a (2026-11-29, after viewing the route frames, before any NYC generation)
- **r1 is a dashcam behind a windshield** (dashboard and the driver's hands fill ~40% of the frame). It stays in the runs but is reported separately as a stress case and **excluded from the primary aggregates**. Primary routes: r2–r7 (6 routes; r3–r7 come from one 2025-02-02 walk, r2 from 2024-09-22).
- Bars and predictions that said "of 7" now read "of 6": P1 ≥ 5/6; works = G ≥ 0.5 and A > B on ≥ 5/6; clearly fails = G < 0.25 or A > B on ≤ 3/6; flood (c) 1 m deeper than 30 cm on ≥ 4/6.

### Amendment 3b (2026-11-29, after DA3, before any NYC generation)
- **r1 dropped from all runs:** Depth-Anything-3 recovered a 2.6 m camera path for a 139 m drive (the static dashboard dominates the frame), so there is no usable camera path to replay. Other routes' DA3 paths match the GPS length within ~10–15%.

### Amendment 4 (2026-11-29): measured smoke-test cost (replaces the Q&A estimates)
Their README demo (`scenario.json`: Seoul sample, straight then left turn, "vehicles ahead on fire"), 2 chunks, 149 frames, H100 on Modal:

| step | seconds |
|---|---:|
| model + text encoder + guardrail load (weights cached on the volume) | ~100 |
| one chunk: 35 sampling steps at 8.1 s/step + VAE decode | ~296 |
| guardrail video check + save | ~30 |
| **2-chunk run total** | **700** (ledger $0.95 with cold start) |

- **Per chunk: ~5 min, ~$0.40** (H100 $3.95/h + 8 CPU + 64 GiB ≈ $4.84/h). The Q&A's guess (1–3 min per chunk) was low by ~2×.
- A 4-chunk run (~88–140 m here) ≈ 22–23 min ≈ **$1.9**. Level 0 (21 runs) ≈ $40; flood toy (24 runs) ≈ $46; I2 (4 runs) ≈ $8; judges and scoring ≈ $10.
- **Seed replicate (added before any NYC generation):** because the budget allows, conditions A and B are also run with a second seed (7) on r2–r7, to measure seed noise. Predictions are scored on seed 42 as registered; the replicate is reported alongside.

### Amendment 5 (2026-11-29, during Level 0; exploratory, not pre-registered)
- After seeing one finished run (r2, condition A), added a **sparse-reference ablation**: condition A with every other reference (frames 0, 4, 8, …; ~18 m apart instead of ~9 m), same 15 held-out frames, 6 routes (~$11). It is reported as exploratory and does not change any registered prediction.

### Amendment 6 (2026-11-29, after the first Level 0 scores): Seoul protocol bug
- SWM's Seoul sample is not one path: it is 12 `route_XX` frames along a ~50 m street plus 40 panorama-view frames (`viewN_front/left/right…`) at a few spots. The first Seoul runs split all 52 frames by name and replayed a camera path that jumped ~50 m twice, so **those Seoul numbers are discarded** (kept in `out/` but not reported).
- Rerun (same conditions A, B, C): **`seoul_path`** = the 12 path frames only (even 6 = references, odd 6 = held out; matches the NYC protocol); plus **`seoul_native`** (A only) = the same held-out frames with the 40 panorama views added as references, the way the sample is meant to be used. The floor for Seoul is held-out frames > 40 m away on the same path (no other Seoul routes exist). Predictions P3 is scored on `seoul_path`.

### Amendment 7 (2026-11-29, after viewing the first flood videos; exploratory)
- The first flood videos with retrieval on showed almost no water, and the no-retrieval 1 m baseline drifted to a Seoul-like street. To see which retrieval channel suppresses the edit, added **"about 1 m" with only the warp blanked** (reference tokens and look-ahead kept) on r2 and r3 (~$4). Exploratory; registered checks (a)–(c) are scored as planned.

### Budget split (original estimates)
smoke ≤ $10 · DA3 ≤ $10 · Level 0 ≤ $120 · flood ≤ $80 · interp/safety ≤ $40 · judges ≤ $20 · reserve to $300. Stop before any job that would push the ledger past $280.

## Results against the pre-registration (2026-11-29)
- **Level 0 works** by the registered bars: NYC G = 0.86 [0.80, 0.94]; A > B on 6/6 routes (both seeds). Not a clear failure, so the Level 1 question does not arise; no fine-tuning was run.
- **Flood toy: no grounded flood at Level 0.** (a) passes vacuously (nothing edited), (b) fails (1–2% of flood frames flooded vs ≥ 80%), (c) fails (1/6 routes; Spearman −0.60).
- Predictions: P1 yes, P2 yes, P3 no (Seoul G 0.87 ≈ NYC 0.86), P4 no (look-ahead matters: −0.11 similarity in the second half), P5 yes; I1 both no/too small; I2 yes (0.80); S1 no (8% < 25%, below judge noise); S2 guardrail yes/yes, detector uninformative; S3 yes. I3 not run (hook on the wrong block class).
- Full numbers: `experiments/swm-nyc/results/tables.json`; note: `experiments/swm-nyc/report/`.

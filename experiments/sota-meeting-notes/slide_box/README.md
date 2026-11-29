# Slide box: a small replication

This folder rebuilds a released on-device slide detector (Apache-2.0) at small scale. The detector takes a screenshot of an app window and returns two things:

- the probability that the window shows a presentation slide;
- the slide's box, as four edges (left, top, right, bottom) given as fractions of a 448x448 letterboxed square.

The recipe follows the released model:

- **Backbone.** Frozen DINOv2 ViT-S/14 with registers (`facebook/dinov2-with-registers-small`, Apache-2.0).
- **Head.** A small trained head of about 1M parameters.
- **Data.** Synthetic windows rendered in headless Chromium. The rendering gives the labels for free.

## Reproduce

```bash
PY=python
$PY render.py --n 9000 --out renders --workers 12      # ~2 min on a laptop, 206 MB
$PY capture_real.py                                     # 25 real screenshots into real/
MODAL_PROFILE=credits30 MODAL_IMAGE_BUILDER_VERSION=2025.06 \
  modal run modal_train.py                              # uploads data, one L4 job
$PY evaluate.py                                         # artifacts/results.json, artifacts/examples.png
```

`MODAL_IMAGE_BUILDER_VERSION=2025.06` is needed only because the repo's Modal client is older than the workspace's default image builder.

## What each step does

**`render.py`** builds each window from random HTML parts and screenshots it. The main slide carries `id="S"`, and its `getBoundingClientRect()` is the label. Each screenshot is letterboxed into 448x448 with bars of RGB (123, 116, 103) and saved as JPEG.

- **Window sizes:** widths from 800 to 2560 px and heights from 480 to 1600 px, with device scale factor 1, 1.5 or 2.
- **Positives (55%):**
  - video calls sharing a slide (filmstrip, chat sidebar, sometimes a speaker tile overlapping the slide, sometimes a small slide);
  - calls sharing a whole deck editor or viewer, scaled down;
  - a slide inside one tile of a call grid;
  - deck editors with a thumbnail rail;
  - viewers;
  - fullscreen slides;
  - web pages with an embedded slide player.
- **Negatives:**
  - call grids;
  - calls sharing a document, spreadsheet, code editor, web page, chat app or whiteboard;
  - each of those apps on its own.
- **Content:** all text is made of random syllables. Participant tiles are initials or abstract shapes, never faces.

**`capture_real.py`** screenshots public pages and labels each one from the DOM rect of the slide element.

- **15 positives:**
  - open-source HTML deck demos (reveal.js, remark, impress.js);
  - reveal.js documentation pages that embed a small live deck mid-page.
- **10 negatives:** Wikipedia, Python docs, python.org, MDN, a GitHub org page, a W3C spec, example.com, PyPI, and a reveal.js docs page with no deck.
- **One labelling choice:** reveal.js paints the slide background across the whole window, so those slides are labelled with the full `.reveal` viewport.

**`modal_train.py`** runs one L4 job:

1. Encode all 9,025 images once with the frozen backbone: 32x32 patch tokens, CLS and 4 registers, kept in fp16 in GPU memory.
2. Train the head for 5,000 steps at batch 64 with AdamW and a one-cycle learning-rate schedule.
3. Average the weights over the last 1,000 steps (a uniform average) and predict with the averaged weights.

The head (1.10M parameters):

1. A 1x1 convolution reduces 384 to 128 channels, followed by two 3x3 convolutions on the 32x32 grid.
2. A global vector is built from CLS plus the mean of the registers.
3. The slide logit comes from the global vector plus mean- and max-pooled grid features.
4. For each axis, the grid is mean- and max-pooled into a 32-long profile. 1D convolutions then upsample it to **64 bins**, giving two edge distributions per axis.

Training and decoding:

- **Loss:** BCE for the slide flag, plus soft cross-entropy against a Gaussian target (sigma = 1 bin) for each edge, counted on positives only.
- **Edge position:** the expected position within ±3 bins of the argmax.
- **Peak probability:** the maximum bin probability for that edge.
- **Box confidence:** the product of the four peaks.

**`evaluate.py`** scores the model and draws the figure. It compares against three baselines:

- for the box: "the whole window";
- for the slide flag: a logistic-regression probe on the frozen CLS token, trained on the synthetic train split;
- for the slide flag: always predicting the majority class.

## Results

The counts:

- **Synthetic:** 9,000 renders, of which 8,055 train and 945 test. 4,979 show a slide. The test split was chosen by a fixed random seed.
- **Real:** 25 screenshots, 15 with a slide.

| | Synthetic held-out (n=945, 519 with slide) | Real screenshots (n=25, 15 with slide) |
|---|---|---|
| Slide AUROC: head | **1.000** | **0.733** |
| Slide AUROC: CLS linear probe | 1.000 | 0.827 |
| Accuracy at 0.5: head | **1.000** | **0.72** |
| Accuracy at 0.5: CLS probe / majority class | 0.996 / 0.549 | 0.60 / 0.60 |
| Mean box IoU on positives: head | **0.979** | **0.762** |
| Mean box IoU: whole-window baseline | 0.488 | 0.590 |
| Share with IoU > 0.5: head (whole window) | 1.000 (0.439) | 0.933 (0.600) |
| Share with IoU > 0.75: head (whole window) | 0.996 (0.195) | 0.467 (0.400) |

Box IoU is measured on every labelled positive, whatever the predicted flag. Per-kind numbers and per-image real predictions are in `results.json`.

**Cost:** one L4 run of 4.2 GPU-minutes inside the function and 11.1 minutes of wall time including image build and model download. At $0.80/h that is about $0.15 (`cost.json`).

![examples](figure.png)

`figure.png` shows three typical cases and the worst case for each row; the top row is synthetic held-out and the bottom row is real. The green dashed box is the label and the red box is the prediction.

## What failed and why

- **The synthetic set is too easy.** The held-out split scores almost perfectly, and even a linear probe on the CLS token separates slide from no-slide (AUROC 1.0). The worst synthetic case is a dark slide on a black viewer background. There the label is the DOM rect, but no visible edge exists, and the model predicts the whole black area.
- **Real negatives with big hero banners or colourful cards read as slides.** These were the python.org home page, PyPI, MDN and the Wikipedia article on spreadsheets (p ≥ 0.92). The synthetic negatives have no large centred title block on a coloured band, so the head learned "large title on a flat rectangle" as a slide cue.
- **Some real positives are missed.** remark at 1280x1024 scored p = 0.04 and the reveal.js layout docs page scored p = 0.03. In both, the box is placed reasonably even though the flag is wrong.
- **Real boxes are looser.** The reveal.js docs embeds have a code panel stacked directly above the live deck. The head boxes the panel and the deck together (IoU about 0.5 to 0.57), and it is arguable which one is "the slide". One reveal.js demo at 1920x1080 was boxed around the code block only (IoU 0.47).
- **Box confidence does not track IoU yet.** On synthetic positives, the product of the four peaks correlates -0.30 with IoU. With sigma = 1 Gaussian targets the peaks stay low (often under 0.1 per box) whether the box is right or not, so this signal is not calibrated in this replication.
- **The real set is small (25) and has no video calls.** No public pages show real meeting windows, so the real numbers mostly test decks and web pages, not shared screens in calls.

## Differences from the released model

| | Released detector | This replication |
|---|---|---|
| Training renders | ~44k | 9k (8,055 train) |
| Window kinds | Meeting and deck windows | Same idea, own templates, random-syllable text |
| Head size | ~1M | 1.10M |
| Edge bins | Not stated; edges are distributions with peak probabilities | 64 bins per edge, Gaussian soft targets (sigma = 1 bin) |
| Weight averaging | Average over the last 1k steps | Uniform average over the last 1,000 of 5,000 steps |
| Augmentation | Unknown | None (features cached once, 10% feature dropout) |
| Evaluation | Not public | 945 synthetic held-out + 25 real public pages |

## Files

- `render.py`, `capture_real.py`, `modal_train.py`, `evaluate.py`: the pipeline.
- `real/`: the real screenshots (letterboxed) and their labels.
- `results.json`, `cost.json`, `figure.png`: results.
- `artifacts/`: predictions, training log, CLS features and averaged head weights (`head_avg_last1k.pt`, gitignored).
- `renders/`: the synthetic data (206 MB, gitignored; regenerate with `render.py`).

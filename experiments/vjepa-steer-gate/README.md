# vjepa-steer-gate

World models, Episode 14: does an edit that moves V-JEPA 2-L's encoder along its curve of motion directions (a spline,
as in arXiv 2612.18975) move the predictor's forecast on Episode 5's MuJoCo clips, and does the same hold for speed?
Edits at layers 12, 16, 20 and 24, on the object's tokens or the whole frame, against 20 random edits of the same size.
Note: `report/index.html`. Pre-registration (with Amendment 1): `PREREG.md`. Result files: `results/README.md`.

| File | Role |
|---|---|
| `modal_app.py` | Modal app `vjepa-steer-gate`: `smoke` (equivalence and timing checks), `encode` (context activations, real future tokens, unedited forecasts with both predictor mask tokens), `steer` (every edit and its forecast, read by six probes), `parity` (S3, against Episode 5's stored vectors). |
| `run.py` | Spawn a deployed function with a $6 cost-cap check and record its call id in `results/calls.jsonl`; wait on a call. |
| `analysis.py` | Local analysis: `args`, `fetch`, `fit` (PCA-64, splines, probes, edit vectors, scorer checks), `effects`, `predictions`. |
| `make_figures.py` | Every figure, the cover and the thumbnail, from `results/`. |
| `reproduce.sh` | Every command in order (`--dry-run`, `--score`). |

Needs Episode 5's clips on the Modal volume `vjepa-physics` (`/n1/clips`, from `experiments/vjepa-physics-features/`);
writes to `/g0/` on the same volume. Run with the repo's `.venv/bin/python`; Modal profile `albertlieyingadrian`,
`MODAL_IMAGE_BUILDER_VERSION=2025.06`. Cost: $5.19 on the Modal bill (one L40S, 1.8 GPU-hours; the in-container ledger counts $3.59 of GPU time).

The predictor checkpoint has ten mask tokens and only token 0 is trained (tokens 1-9 are zero); `transformers`
5.22.2 uses token 1 unless told otherwise. This study passes token 0 (`predict(..., mask_index=0)` in `modal_app.py`)
and records token 1 beside it.

# vjepa-physics-features

World models, Episode 5: do V-JEPA 2's block-sparse features track exact MuJoCo physics rather than pixel shortcuts
(W1), and does pushing the encoder along a velocity manifold move the predictor (W2)? Note: `report/index.html`.
Pre-registration: `PREREG.md`. Result files: `results/README.md`.

| File | Role |
|---|---|
| `physics_scenes.py` | MuJoCo scenes: motion clips (speed decorrelated from pixel travel), occlusion clips, counterfactual futures, per-tubelet labels and shortcut cues. Reuses the scene code of our earlier 3D-speed study, copied into `p19/scenes.py`. |
| `modal_app.py` | Modal app `vjepa-physics`: `render_all`, `encode` (V-JEPA 2 activations on object tokens), `featurize` (BSF / SAE training and per-unit scoring), `steer`, `hidden_check`. |
| `bsfkit.py` | Dictionary training wrappers around the block-sparse featurizer and the per-unit ridge scoring (`score_units`). |
| `run.py` | Spawn a deployed function with a cost-cap check and record its call id; wait on a call. |
| `analysis.py` | Local analysis: `fetch`, `audit`, `raw`, `specs`, `w1`, `w2`, `dose`, `depthcheck`, `predictions`. |
| `make_figures.py` | Every figure, the cover and the thumbnail, from `results/`. |
| `reproduce.sh` | Every command in order (`--dry-run`, `--score`). |

Run with the repo's `.venv/bin/python` for analysis and any Python with the `modal` client for `run.py`. Modal
profile `albertlieyingadrian`; set `MODAL_IMAGE_BUILDER_VERSION=2025.06`.

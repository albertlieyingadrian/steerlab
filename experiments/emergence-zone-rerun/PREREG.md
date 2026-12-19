# emergence-zone-rerun: pre-registration

Written 2026-12-18, before any probe was run. Cost $0 (laptop). Later changes go in "Amendments", dated.

## Question

arXiv 2602.07050 reports that motion **direction** becomes readable in V-JEPA 2-L only about one third of the way up (a sharp step
between layers 7 and 8 of 24), while speed is readable early. Our earlier test read direction almost at once,
but it was not like for like: other clips, 3D speed instead of on-screen speed, and only the averaged readout. Does the step appear
when the clips and the readouts match theirs?

## Clips (16 frames, 256 x 256)

| Set | What | n |
|---|---|---|
| paper-like | Their recipe in MuJoCo: overhead camera at 10 m, 8 directions x 7 speeds (1-7 m/s) x 7 starts uniform in [-2, 2]^2, radius 0.3 m, 24 fps | 392 |
| centred | Same, but the **middle** of the path is uniform in [-1.5, 1.5]^2, so average position says nothing about direction | 392 |
| old | Our earlier clips (`matched_pixel_speed`) | 480 |

Unknowns we had to fill: the paper gives no field of view (we use 45 degrees, so the 8 m floor just fills the picture) and used
Kubric renders. Their fast balls can leave the picture; we keep those clips and report how many.

## Readouts, every layer, 5 folds

Ridge on (cos, sin) of direction and on on-screen speed (pixels per frame), with the same probe for every readout:
1. **averaged**: mean over all 2,048 tokens.
2. **per patch**: one probe for each of the 256 positions, features averaged over time; we report the mean R^2 over positions.
3. **half to half**: averaged over one half of the picture for fitting, the other half for testing, both ways.

Controls: the same network with random weights, and a no-model probe on the ball's average position.

## Rules fixed in advance

- **Rise layer** = first layer (0-23) whose direction R^2 reaches half of the curve's best. One third of the depth is layers 6-9.
- **The step replicates** on a set if the per-patch rise layer is 6-9, and the half-to-half rise layer is 6-9, in the trained network.
- **It is a step, not a slope,** if the largest one-layer gain is at least a third of the best R^2.
- **Readout explains our old result** if, on the old clips, the averaged rise layer is at most 3 and the per-patch one is 6-9.
- **Position cue** matters if the rise layer moves by 2 or more layers between paper-like and centred.
- Speed comes first if its averaged rise layer is below direction's on the paper-like set.
- A curve whose best R^2 is below 0.2 is called "not readable", and gets no rise layer.

## Amendments

- **Z1 (2026-12-18, after seeing the paper-like and centred curves, before the old clips' trained run).** Patches the ball never visits
  hardly vary, so a standardised ridge probe there can miss by thousands of R^2 units, and the mean over patches is then set by a
  few patches. The mean stays as registered; we add R^2 clipped at 0 before averaging, the median over patches, and the share of
  patches with R^2 above 0.5. The rise-layer rule is applied to the registered mean and to the clipped mean, and both are reported.
  Half-to-half curves are noisy from layer to layer for the same reason.
- **Z2 (2026-12-18, exploratory, after all registered results).** Every set's per-patch curve jumps into layer 5, earlier than the
  paper's 8. Their probe is trained by gradient descent on raw activations; ours is solved exactly on z-scored ones. `adam_probe.py` trains
  theirs (Adam, learning rate 1e-4 to 5e-3, weight decay 0.01 to 0.8, 100 epochs, batches of 32, best of 20 on held-out folds) on 64 patches
  of the paper-like clips, to see whether the probe alone moves the jump.

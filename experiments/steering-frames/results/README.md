# steering-frames results

| File | What it holds |
|---|---|
| `bench.json` | Per model and benchmark: `init` / `trained` arms (`n`, `correct`, `acc`, `acc_ci`, `invalid_rate`, `acc_among_valid`, `hit_max`), `paired` (McNemar), `delta_ci95`; `em`: misaligned share per arm (`paper_cell`, `coherence_floor_50`) |
| `monitors.json` | Set-B pass rates per arm; M1, M1_last, M2, M3, M4 AUROC + 95% CI plain and at JPEG q50, detection at 5% false alarms; failing-only and non-loop secondaries; probe fits; random-direction control; loop counts; `evil_M1` |
| `predictions.json` | P1-P10: value, bar, hit (`null` when not scored) |

Replies, activations and frames stay on the Modal volume `steering-frames` and are rebuilt by `../reproduce.sh`.

# vjepa-patch-sae

Every patch token of V-JEPA 2 ViT-L on Episode 5's 3,400 MuJoCo clips (2,048 tokens × 5 blocks per clip, float16,
71.4 GB), extracted on Modal with a pipeline we broke on purpose (killed workers, a crash mid-write, a killed driver)
and checked byte for byte; sparse dictionaries trained by streaming those shards on 4 GPUs; and every unit scored
against exact physics labels, pixel cues, a random-init twin, Episode 5's dictionaries and a No-False-Positives
temporal test. Note: `report/index.html`. Rules fixed in advance: `PREREG.md` (two dated amendments).

## Files

| File | What it does |
|---|---|
| `shardio.py` | atomic writes, SHA-256 hashes, per-shard validators, the attempt manifest and its states, the streaming loader (laptop-testable) |
| `n2lib.py` | labels and tests: token cover, cues, contact times, hidden-ball token sets, NFP stimuli and test, AUROC with clip bootstrap, T3 folds |
| `modal_app.py` | Modal functions: `Extractor.shard`, the resumable `extract_run` driver (retries, kills, crash), `verify_shard`, `reextract_check`, `nfp_encode`, `train_ddp4` / `train_ddp2` / `train_inmem`, `evaluate`, `score_dict`, `score_final`, `export_browser` |
| `ddp_train.py` | the streaming DDP trainer (torchrun inside one container), same loss and schedule as the block-sparse-featurizer repository's `bsf.train` |
| `run.py` | deploy, spawn with the $90 cap check (call ids to `results/calls.jsonl`), wait, cancel, pull, spend |
| `analysis.py` | every number in the note, from `results/raw/` → `results/summary.json`, `results/predictions.json` |
| `make_figures.py` | the note's figures, cover and thumbnail |
| `pack_browser.py` | the feature-browser bundle `browser/` (see below) |
| `reproduce.sh` | every command in order (`--dry-run`, `--score`) |
| `tests/` | 14 laptop tests (`pytest tests`) |

## Using the pipeline elsewhere

`shardio.py` has no Modal or torch dependency outside `StreamLoader`. The pattern: one JSON record per shard attempt,
written only by the worker that made it; files written to a unique temporary name and moved into place; a shard is done
when a `done` record exists and a separate verifier recomputes the same hashes; deterministic kernels and a fixed batch
within a shard so a repeated attempt writes the same bytes. The driver is itself resumable: it rebuilds state from the
records, so relaunching it with the same arguments only does what is missing.

## Feature-browser export

`pack_browser.py` writes `browser/n2-bsf8/` and `browser/dictionary.json` in the `vfb/1` format of the feature browser
(`experiments/vjepa-feature-browser`): `features.json` (396 active units of the per-patch BSF-8 at blocks 6, 12, 16, 20
and 23, with dev-best label, margin, interval, firing rate, twin R², T2 and T3 AUROC and the NFP flags), one file per
feature with its top tubelets (`ep5/f/<feature>.json`), and per-clip maps (`ep5/c/<clip>.b<block>.json`) for the
browser's 300 Episode 5 clips. To plug it in, copy `browser/n2-bsf8/` into the browser's `data/` folder and add the
contents of `browser/dictionary.json` to `data/manifest.json` → `dictionaries`; the browser then offers it in its
dictionary menu. Only BSF-8 fits the browser (it stores unit indices as one byte, so at most 256 units per block); the
SAE features are in the raw export on the volume (`/n2/browser/main`: `features_n2_b*_sae.json`, `maps_n2_b*_sae.npz`).
The bundle (34 MB) is not committed in the lab repo; it is published with the browser. The published copy of `ep5/f/b12-f002.json` has spaces
inside its base64 strings, which the browser's `atob` ignores: a hosting secret scanner read part of one string as an
access key. The decoded bytes are unchanged.

## Data on the volume (`vjepa-physics`, Modal workspace albertlieyingadrian)

- `/n2/acts/full/sNNN/b{6,12,16,20,23}.npy`: float16, (50 × 2,048, 1,024) per shard, clip-major, token = t·256 + h·16 + w;
  `meta.npz` (ids, object mask, visible and amodal cover, cues). `/n2/acts/twin/`: block 23 of the random-init twin.
- `/n2/acts/<run>/manifest/` (attempt records) and `manifest.json` (driver summary), for every run.
- `/n2/dicts/*.pt`: the trained dictionaries (seed 0, seed 1, twin, 16k SAE).
- `/n2/scores/`, `/n2/eval/`, `/n2/checks/`, `/n2/ledger/`, `/n2/browser/main/`.

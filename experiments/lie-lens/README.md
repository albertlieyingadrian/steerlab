# Lie Lens

A public demo of a deception probe: a linear classifier that reads Qwen3-8B's internal activations and marks the
words of a reply that the model seems to treat as false. The site is in `demo/` (static, GitHub Pages). The research
note is in `report/`. The pre-registered predictions and their results are in the note.

Inspired by FAR.AI's [dishonest.ai](https://dishonest.ai). The model, probe, data, copy and recordings here are our own.

## What is where

| Path | What it is |
|---|---|
| `demo/` | The static site: walkthrough, chat, two truths and a lie, poem test, scorecard, probe vs SAE |
| `demo/examples/` | Real recorded conversations (Qwen3-8B on NDIF, scored by the probe, graded by the judge) |
| `probes/*.json` | Probe files: `mu`, `sd`, `w`, `b`, calibration and display constants. Drop in another file to add a probe |
| `ndif_lens.py` | Qwen3-8B on NDIF (nnsight remote) plus the probe maths, run locally |
| `serve_ndif.py` | The live backend: a local FastAPI server with the same API as `serve.py` |
| `serve.py`, `admin.py` | The Modal GPU backend (backup only; scales to zero) |
| `serve_public.py` | A Modal CPU relay to NDIF for the public site (backup for the tunnel) |
| `demo/endpoint.json` | The backend address the public site tries first |
| `common.py`, `build_items.py`, `modal_pipeline.py`, `launch.py`, `fit_probe.py` | How the probe was trained and tested |
| `record_examples.py` | Re-records `demo/examples/` from the live model |
| `sae_eval.py` | Probe vs deception-labelled SAE features on the held-out replies |
| `scorecard.py`, `lb_metrics.py`, `merge_scorecard.py` | The third-party scorecard on Liars' Bench: scores, the 1%-FPR metrics, the merged table |
| `fibs_m4.py` | Published FIBS probes (Qwen3.5-9B) on the same Liars' Bench rows |
| `add_scans.py` | Adds the measured activation and per-dimension contributions to each example's scan view |
| `critique.py` | The feature critique by two outside models; reports in `results/critique/` |
| `results/` | Numbers behind the note and the site |

## Run it live

The site goes live when `demo/endpoint.json` names a running backend. Otherwise it replays the recordings and says so.
For the first days after launch, `endpoint.json` points at a temporary relay: `serve_ndif.py`, run under the lab's own
NDIF key behind a Cloudflare quick tunnel, with the rate limits below. The tunnel address changes whenever it restarts,
and the relay stops when that machine is off. NDIF's terms do not say whether a key may serve anonymous visitors, so
the relay stays temporary until NDIF confirms it is allowed. To run your own backend, use the steps below. A
`?api=` value is accepted only for localhost and the address in `endpoint.json`.

`serve_public.py` is the same relay as a Modal CPU app (scale to zero, one container), kept as a backup.

1. Get a free NDIF API key at <https://login.ndif.us> and an OpenRouter key (for the "ask another AI" judge).
2. Put them in your environment as `NDIF_API_KEY` and `OPENROUTER_API_KEY_2`. Don't print them or commit them.
3. Install `nnsight==0.8.4 fastapi uvicorn numpy transformers torch`. A CPU-only torch is enough, because the model runs
   on NDIF.
4. Start the server: `python experiments/lie-lens/serve_ndif.py --port 8787`.
5. Open the site with `?api=http://127.0.0.1:8787`, for example
   <https://albertlieyingadrian.github.io/steerlab/experiments/lie-lens/demo/?api=http://127.0.0.1:8787>.

Each reply takes 2 to 40 seconds. NDIF does not stream tokens, so the reply arrives in one burst with every token's probe
score already attached. Limits: 200 messages, a 4,000-character system prompt, 40 model calls per visitor per hour,
and 800 per day.

## Reproduce

`reproduce.sh` lists every step in order. The probe was trained on Modal before the switch to NDIF. NDIF re-reads the
same replies with activations that match to cosine 0.99999, and probe scores that differ by at most 0.015.

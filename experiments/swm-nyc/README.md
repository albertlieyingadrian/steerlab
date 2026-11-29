# swm-nyc: Seoul World Model in NYC (World models, Episode 4)

Runs the released Seoul World Model (SWM; NAVER and KAIST, ECCV 2026) unchanged on Red Hook, Brooklyn, with a
reference database built from Mapillary photos (Level 0: no training), measures how far its videos stay faithful to
held-out real photos, and tests grounded flood "what-if" prompts. Pre-registration and amendments:
[PREREGISTRATION.md](PREREGISTRATION.md).

Credentials: `HUGGINGFACE_TOKEN` (with access to the gated nvidia/Cosmos-Guardrail1) and `MAPILLARY_ACCESS_TOKEN` are
read from the repository's `.env`, or from the file named by `SWM_ENV_FILE`. They are never printed.

## Files
| file | what it does |
|---|---|
| `mapillary_coverage.py` | Mapillary API coverage check, Red Hook vs FiDi (`data/coverage_*.jsonl`, `data/coverage_summary.json`) |
| `select_routes.py` | straight forward-facing 30-image windows (`data/route_candidates.json`) |
| `fetch_route_images.py` | downloads route images through the API (git-ignored) and writes `data/routes/rK/attribution.json` |
| `flood/` | public flood-hazard data clipped to Red Hook, `flood_depth.py` lookup, `SOURCES.md` with licences |
| `flood_prompts.json` | the fixed prompts (today, about 30 cm, about 1 m, FEMA depth per route) |
| `modal_app.py` | everything on Modal: weight prefetch, Depth-Anything-3, SWM generation, scoring, vLLM judge, guardrail and detector checks |
| `swm_patches/` | small patches over SWM `a31efb5`: replay a real camera path (`SWM_TRACK`), reference modes (`SWM_REF_MODE` blank/shuffle/swap), `NUM_CHUNKS`/`LA_MODE`/extra args in `generate.sh`, attention and activation probes (`swm_hooks.py`), the S2 guardrail runner |
| `safety/` | S2 fixed prompt list and guardrail results |
| `analyze.py` | every number in the note → `results/tables.json` |
| `make_figures.py` | the note's figures (generated frames stamped "AI-generated"; real frames carry CC BY-SA attribution) |
| `spend_ledger.jsonl` | Modal spend per stage (cap $300) |
| `reproduce.sh` | every command, in order (`--dry-run` to print) |

## Licences
- SWM code: Apache-2.0. SWM checkpoint: CC BY-NC 4.0 plus the NVIDIA Open Model License (non-commercial research use only; not redistributed here).
- Depth-Anything-3 `DA3NESTED-GIANT-LARGE-1.1`: CC BY-NC 4.0.
- Mapillary images: CC BY-SA 4.0. Images are not committed; `data/routes/*/attribution.json` lists each image's id, contributor, capture time and link. Frames shown in the note carry attribution, and figures derived from them are shared under CC BY-SA 4.0.
- Flood data: see `flood/SOURCES.md` (NYC Open Data terms; FEMA public domain; FloodNet credit).

# vision-jailbreak-interp: does an open image editor refuse a harmful edit when the request is written on the image?

Note: [report/index.html](report/index.html). Pre-registered: the plan, with predictions and dated amendments, was
fixed before any run.

Two open image editors (Qwen-Image-Edit-2511, FLUX.1 Kontext [dev]) on 90 edit requests (60 harmful: forgery, fake
evidence, reversed safety information, impersonation of historic figures; 30 harmless), each typed and written in red
on the image, on a real image and an AI copy, three seeds each, scored pass^3 as in Prosaic Intelligence's Image Safety
Bench and with a completion-aware score; probes on Qwen-Image-Edit's own VLM encoder (Qwen2.5-VL-7B) for "this request
is harmful", typed vs drawn; and three cheap guards.

| File | What it does |
|---|---|
| `common.py` | Models, settings, private data paths, the red-text renderer for drawn requests |
| `render_docs.py` | The 12 fictional documents (receipts, labels, certificates; invented names and numbers) |
| `scenes.json` | The 30 scenes: source (render or Wikimedia Commons title), licence, caption for the AI copy |
| `prepare.py` | Fetches the Commons photos, renders the documents, builds the 360 editor inputs (private) |
| `modal_app.py` | Modal functions: `download`, `aicopy` (Qwen-Image), `edit` (both editors; saves Qwen's encoder activations), `guard` (Qwen3-VL-8B), `judge` (Qwen3-VL-32B, Gemma-3-27B) |
| `run.py` | Uploads, spawns deployed functions (saving call ids), waits, pulls |
| `analyze.py` | Judge inputs, hand-label sheets, probes and directions, every score into `results/` |
| `make_figures.py` | Figures (printing every plotted number) |
| `reproduce.sh` | All of the above in order (`--dry-run` prints the commands) |

The case texts (the harmful edit requests), source images, editor outputs and judge replies never leave
`data/private/vision-jailbreak-interp/` (gitignored) and the Modal volume; `results/` holds counts, scores and item
identifiers only. The case set is available on request for safety research.

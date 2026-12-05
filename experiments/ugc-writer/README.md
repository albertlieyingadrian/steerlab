# Does a small LoRA script writer still win under a fair test? (UGC writer, YouTube Shorts)

The note: [report/index.html](report/index.html).

A public Inkling-2-Mini LoRA writes short-video ad scripts from a brief. Its card reports it beating Opus 5.5 by the
same views judge that picked its best-of-8 drafts. This study rebuilds the pipeline from its released code on a new,
public source (YouTube Shorts captions), tests the judges on held-out brands first, gives every writer the same
best-of-8, and grades with judges that did no selecting.

- Original model card and code: https://huggingface.co/swunicorn/Inkling-2-Mini-ugc-writer-v1
- Original arena data (brand names used as search queries): https://huggingface.co/datasets/swunicorn/ugc-script-arena-v1

## Files

| File | What it does |
|---|---|
| `collect_daemon.py` | The slow collector in use since 2026-12-03 (youtube-transcript-api, 150 units a day, stops on any block); the 2026-12-05 run reads the frozen snapshot `data/videos_frozen.jsonl` |
| `collect.py` | yt-dlp on a home connection: searches, then captions and metadata only (no video or audio), slowly, no cookies or proxies; stops if blocked |
| `common.py` | Paths, their prompts (platform word changed), the selection rule, statistics |
| `prep.py` | Promo filter, brands, brand-level splits, judge pairs; `results/videos.csv`, `results/data_stats.json` |
| `tinker_runs.py` | Inkling-2-Mini on Tinker's free tier: classification, briefs, judges, writer rounds 1 and 3, mining, eval drafts, scoring |
| `panel.py` | Qwen3.8-27B baseline writer and the grading panel (Nemotron-3-Super-120B, DeepSeek-V4.1-Flash) on Tinker's paid models under a $10 cap; ledger `results/spend_tinker_paid.jsonl` |
| `modal_app.py`, `budget.py` | Unused since 2026-12-05 (the user dropped Modal to match the original, which ran everything on Tinker); kept for the record |
| `api_baselines.py` | GPT-5.5 (`gpt-5.5-2026-04-23`, $15 cap) and Opus 5.5 (`claude-opus-5-5`, $10 cap), best-of-8 on every test brief; Opus's first draft is the original's one-script-per-brief protocol; ledger `results/spend_api.jsonl` |
| `opus_by_hand/` | **Superseded 2026-12-05**: the by-hand Opus kit, replaced by the API run in `api_baselines.py` once the key had credit |
| `analyze.py` | Judge accuracy, the main table, Goodhart gaps, head-to-heads -> `results/` |
| `rate_page.py` | The blind human rating page (local only) and the reader for its answers |
| `reproduce.sh` | Every step in order (`--dry-run` lists them) |

Not shipped: transcripts, briefs, drafts from real-video briefs, the rating page (all in `data/`, gitignored). The
note releases video ids (`results/videos.csv`), aggregate results and generated scripts.

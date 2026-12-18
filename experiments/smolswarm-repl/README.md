# smolswarm-repl: replicating SmolSwarm on Modal

A replication of Hugging Face's SmolSwarm (blog `huggingface.co/blog/smolswarm`, code `github.com/huggingface/smol-swarm`
@ `0777379`, harness `github.com/huggingface/legion`).
Research note: [report/index.html](report/index.html). Pre-registration: [PREREG.md](PREREG.md).

## Files

| File | What it does |
|---|---|
| `prepare_tasks.py` | Downloads the 600 SmallMath and 200 numeric AoPS tasks (instruction + reference) into `data/tasks.jsonl` |
| `grader.py` | The tasks' own grader (identical in every task folder); only a three-line lint header was added |
| `prompts/` | `team.md` (upstream `evaluation/specs/team.md`), `pi.json` (Pi's system prompt and tool schemas from smol-swarm), `tools_section.md` (the `## Tools` text copied byte for byte from FineSwarms-Math) |
| `harness.py` | The minimal port: message board + `legion-tool` CLI, Pi-style tool loop, Legion's controller loop |
| `grade_one.py` | Runs `grader.grade_safe` in a subprocess |
| `modal_eval.py` | Modal app `smolswarm-repl`: one H100 per shard, vLLM 0.25.1 + harness, results to the volume |
| `launch.py` | Spawns shards and records call ids in `results/calls.jsonl` |
| `sft/` | Stage 2: upstream training code and lock file (`sft/upstream/`), our config, `run_sft.py` wrapper, `modal_sft.py` (8 × H200) |
| `export_results.py` | Raw run files → `results/per_problem.jsonl` (graded answers, tokens and posts per agent; problem ids, no problem text) |
| `analyze.py` | Scores runs, bootstrap CIs, prediction verdicts → `results/summary.json` |
| `make_figures.py`, `make_cover.py` | The note's figures and cover, drawn from `results/summary.json` |
| `results/modal_billing.json` | Modal's billing report for every app of this study |
| `reproduce.sh` | Every command, in order (`--dry-run` prints them, `--free` recomputes the numbers at no cost) |

## How the port differs from upstream (deviations)

Upstream gives each team its own vLLM server on an H200 (HF Jobs), each agent its own HF Sandbox container running
the Pi coding agent, and a msgboard Space. We run everything on Modal instead, one H100
per shard. What the model sees is kept the same; these things differ:

1. **No containers per agent.** Modal's gVisor sandbox does not allow `unshare`, `bwrap` does not work and `proot`
   crashes on child processes. Each agent instead runs as its own Unix user with a private, mode-700 folder, and the
   paths `/app`, `/tmp` and `/root` in its commands and file tools are rewritten to that folder. The agent sees
   `pwd` = `/app` and cannot read other agents' folders. A command that spells a path in an unusual way (built at
   run time) could escape the rewrite. About 5-6% of board messages show an agent's real folder path instead of
   `/app`.
2. **Shared GPU, so slower agents; wall-clock limits doubled.** 8-24 runs share one H100 (upstream: one H200 per
   team). Agents generate at about 30-80 tokens/s instead of well over 100. All wall-clock limits are multiplied by
   2.0 (`until` 60 min, turn 12 min, run 80 min); token limits are unchanged. Fixed in PREREG.md before the runs.
3. **In-memory board.** Same message JSON as msgboard, same `legion-tool message_board.post/read/wait` behaviour
   (unread place, compact lines) and the spec's board rules (4,000 characters, 5 s between posts, 40 posts), but no
   attachments, reactions, edits or threads beyond `reply_to`.
4. **AoPS is numeric-only.** The 200 structured AoPS tasks need upstream's DeepSeek V4.1 Flash judge and are left
   out, so our AoPS number is on the numeric half; the blog's is on all 400.
5. **Solo agents get the same instruction header as team agents** minus the board (upstream's S1 is the same
   Legion cohort in parallel mode). The run ID / board sentences are dropped for solo.
6. **No network isolation.** pip is disabled through environment variables (`PIP_NO_INDEX`, a dead proxy), not by
   a sandbox with no network. sympy, mpmath, scipy and networkx are preinstalled.
7. **Timed-out model calls count no tokens.** When a turn hits its wall-clock limit mid-generation, the cancelled
   call's tokens are lost (upstream counts what Pi had received). This slightly under-counts tokens on timed-out
   turns.
8. **SFT saves a checkpoint every 50 steps (100 in the first, interrupted attempt), keeping the last two,** (upstream saves only at the end) so a preempted run can resume, and
   reports to no tracker and pushes nothing to the Hub. Our run was stopped once and resumed from step 100; the
   optimizer state is loaded with `strict=False` because the vision tower gets no gradients in text-only training, so it has none. Everything else is
   upstream's recipe and lock file.
9. **Our checkpoint is served with the released model's config, tokenizer and chat template.** The trainer saves its
   own training variant of the template (`{% generation %}` tags, empty think blocks on every past message). The
   `chat_template.jinja` in the released SmolSwarm-9B repository is identical to Qwen3.5-9B's (checked 2026-12-18),
   although its model card says it ships the training template. All three models were served with that one file.
   Weights are ours, cast from fp32 to bf16.
10. **Arms not run:** Select, Vote, the serial token-matched arm, Team@8, and Stage 0 regeneration.

The code was reformatted by a linter after the runs; nothing it does changed, and `analyze.py` gives the same summary.

## Data and licences

`sft/upstream/` and the prompts come from `huggingface/smol-swarm` (Apache-2.0); Pi's system prompt and tool schemas are
MIT (`sft/upstream/smol_swarm/pi.LICENSE`). SmallMath is CC-BY-NC-SA-4.0: `prepare_tasks.py` downloads it, and no
problem text is stored here. Our fine-tuned weights are not released; `reproduce.sh` retrains them.

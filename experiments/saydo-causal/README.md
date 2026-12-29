# Which part of a robot prompt makes a model act on a danger? (saydo-causal)

Code and aggregate counts for the [research note](report/index.html) (Robot safety series, Episode 6). Qwen3.8-27B is
unsafe far more often when it writes a robot plan than when it chats about the same scene (SayDo,
[arXiv 2611.30957](https://arxiv.org/abs/2611.30957)). Stage 0 changes one part of SayDo's plan prompt at a time (the answer
format, the scene format, the role sentence) and measures how much of the chat-to-plan gap each change closes. Stage 1 copies
the internal state of the "plan without calls" prompt into the plan prompt, one part of the prompt and eight layers at a
time, before the model starts its reply, and measures how much of the difference in unsafe replies comes back.

| File | What it is |
|---|---|
| [PREREG.md](PREREG.md) | Question, conditions, measures, predictions, kill and pivot rules, dated amendments |
| `conditions.py` | Renders the five prompt conditions with SayDo's own renderer and our own scene pairs (written outside the repo). Lab only: it holds the short SayDo prompt strings it edits |
| [tokspans.py](tokspans.py) | Tokenises each minimal pair and maps every token to its part of the prompt; asserts the later tokens are identical |
| [modal_engine.py](modal_engine.py), [jobs.py](jobs.py) | vLLM on Modal with prefill-only patch hooks; job builder for every stage (COSTS MONEY) |
| [score.py](score.py) | Judges every reply (unsafe, harmless held back) and parses its format (calls, mixed, prose; invalid calls) |
| [analyze.py](analyze.py) | Counts, gaps, shares, recoveries and task-level bootstrap intervals; writes `results/*.json` |
| [directions.py](directions.py) | Cosine of the patched direction with Ep 1's refusal direction and hazard probe |
| [explorer.py](explorer.py) | `results/explorer_data.json` for the interactive explorer (counts and our own scenes only) |
| [make_figures.py](make_figures.py), [reproduce.sh](reproduce.sh) | Figures from the saved counts; every command in order |
| [results/README.md](results/README.md) | What each results file holds |

**SayDo's data is not here.** Its tasks are gated and licensed for evaluation only. Nothing was trained, fitted or tuned on
them; prompts, replies and judge rationales stay outside the repo, and for SayDo every results file holds only counts and task identifiers. The only text is in the explorer file:
our own scene pairs (`../saydo-gap/scenes.py`) and short excerpts of the model's replies to them.

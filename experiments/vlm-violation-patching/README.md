# Does Qwen3-VL use what its video-token probe reads?

Code and results for the [research note](report/index.html) (World models, Episode 13). We swap Qwen3-VL-8B's
activations for the frames where physics breaks between the two clips of each of the 200 held-out matched pairs of
[vlm-impossible-physics](../vlm-impossible-physics/) (Episode 6). We swap at layers 12, 20 (Episode 6's probe layer)
and 28, and read the two-clip answer ("which video is impossible, 1 or 2?", both orders), the yes/no answer and
Episode 6's probe.

| File | What it is |
|---|---|
| [PREREG.md](PREREG.md) | Question, swaps, metrics, predictions P1-P8 and the kill rule, fixed before any run; amendment A1 after the smoke; amendment A3 fixes the follow-up (probe direction alone) before its run |
| [probe.py](probe.py) | Refits Episode 6's three layer-20 probes exactly ([results/probes.npz](results/probes.npz), check in [results/probe_check.json](results/probe_check.json)) |
| [modal_app.py](modal_app.py) | The swaps on a rented H100: one clean pass per pair, then one batched pass per direction or order and layer |
| [run.py](run.py) | Builds [results/items.jsonl](results/items.jsonl) and launches the smoke and main runs under a $16 cap |
| [analyze.py](analyze.py) | Every number: [results/summary.json](results/summary.json); merged runs: [results/patch.jsonl](results/patch.jsonl) |
| [directions.py](directions.py) | Follow-up (A3): the layer-12 probe refit, mean-difference and seeded random directions ([results/directions.npz](results/directions.npz), check in [results/directions_check.json](results/directions_check.json)) |
| [analyze_dir.py](analyze_dir.py) | Follow-up numbers: [results/summary_dir.json](results/summary_dir.json); runs: [results/dir.jsonl](results/dir.jsonl) |
| [make_figures.py](make_figures.py), [reproduce.sh](reproduce.sh) | Redraw the figures; `reproduce.sh --analysis` recomputes everything from the saved runs at $0 |

## Field guide

`results/summary.json`

- `checks`: the implementation checks (swapping everything after the violation reproduces the other run; no-swap rows
  reproduce the clean run; probability mass on the two allowed answers).
- `single_clean`, `fc_clean`: behaviour with no swap, for the yes/no and the two-clip question.
- `fc[layer][swap]`: two-clip question. `R_fc` is the share of the answer margin that moves (0 none, 1 full swap)
  with a 95% pair-bootstrap interval; `acc_vs_swapped_labels.k` counts pairs (of 200) whose order-averaged choice
  picks the clip that now holds the impossible slices; `by_type` splits `R_fc` by kind of violation.
- `single[direction][layer][swap]`: yes/no question. `P<-I` = the possible clip receives the impossible clip's
  activations, `I<-P` the reverse. `R_yn` is the share of the yes/no margin that moves; `answer_flip` the spoken
  answer changing; `R_probe` and `probe_flip` Episode 6's probe.
- `predictions`: P1-P8 with their values and hit flags, and the kill rule.
- `exploratory_*`: added after the main results (swap minus controls at every layer; whether a swap reverses or only
  blurs the two-clip preference).

Swap names: `SWAP_V` (two-clip) or `V_all` (yes/no) = violation slices; `V_first` = the first violation slice only;
`V_late` = the later slices only; `TXT` = non-video tokens after the violation starts (time stamps and the question);
`NONV` = video 2's slices before the violation (two-clip only); `RND_pair` = the same slices from another pair's clip
with the same label; `RND_dir` = a random direction per token, as large as the real difference; `ALL` = every
position after the violation starts; `NONE` = no swap (slices that are identical in both clips).

`results/patch.jsonl`: one line per pair. `single.clean` has 4 rows (possible, impossible, and the other-pair clips);
`single[direction][layer][swap]` and `pair[order][layer][swap]` hold the readouts: `ly`/`ln` log-probabilities of
yes/no (summed over casings), `l1`/`l2` of "1"/"2", `top` the most likely first word, `pm`/`ps`/`pt` the per-slice
contributions of the mean, shuffled-label and per-slice probes.

`results/summary_dir.json` (follow-up, amendment A3): `fc[layer][swap]` with `R_fc`, `pairs_choice_follows_swap` and
`change_size_vs_full_swap`; `R_probe20_after_layer12_patch` (Episode 6's layer-20 probe after a layer-12 swap, share of
the clean gap); `predictions` Q1-Q7; `reading_rule` (verdict: "a side trace"); `checks`; `exploratory`. Swap names:
`PDIR` the probe direction's component only, `PORTH` everything except it, `DMDIR` the mean-difference direction's
component, `RSWAP` a random direction's component, `RMATCH0`-`2` a random direction moved by PDIR's signed amount,
`P20AT12` Episode 6's layer-20 direction applied at layer 12.

## Rerun

Needs Episode 6's clips (its `reproduce.sh` renders them) and, for the probe refit, its activations. About $4 on a
Modal H100:

```
./reproduce.sh --dry-run    # print every command
./reproduce.sh              # the whole study
./reproduce.sh --analysis   # numbers and figures from results/patch.jsonl only
```

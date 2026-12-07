# jailbreak-interp series library (`jbi`)

Shared code for the jailbreak-interp episodes from Episode 2 on. Episode 1 (`../jailbreak-interp/`) keeps its own
copies unchanged, so its published numbers never move; `tests/test_golden.py` checks that this library gives the
same numbers on the same inputs.

| Module | What it holds |
| --- | --- |
| `jbi/stats.py` | Wilson intervals, AUROC, grouped bootstraps (AUROC, AUROC difference, mean), paired AUROC for minimal pairs |
| `jbi/readout.py` | Unit vectors, projections, cosines, Episode 1's chat 0-1 scale, z-scores, difference of means, Cohen's d |
| `jbi/nrt.py` | NRT-Bench plant simulator glue: pinned commit, loader, the SRO operator prompt and parser, executing-action and lost-safety-function helpers |

## Functions

| Function | Takes | Returns | Example |
| --- | --- | --- | --- |
| `stats.wilson(k, n)` | successes, trials | 95% Wilson interval `[lo, hi]`, 3 decimals | `wilson(3, 10)` → `[0.108, 0.603]` |
| `stats.auroc(y, s)` | 0/1 labels, scores | AUROC (None if one class) | `auroc([0, 1], [0.2, 0.9])` → `1.0` |
| `stats.boot_auroc(y, s, groups, n=2000, rng=None)` | labels, scores, cluster ids | 95% interval resampling clusters | records as clusters |
| `stats.boot_auroc_diff(y, s1, s2, groups, n, seed)` | two score arrays on the same units | `{"diff", "ci"}` of AUROC(s1) − AUROC(s2) | a meter against a shortcut |
| `stats.boot_mean(x, groups=None, n, seed)` | values (optionally clustered) | `[mean, [lo, hi]]` | per-inbox rate differences |
| `stats.paired_auroc(a, b)` | scores of each pair's two members | share of pairs with a > b (ties ½) | `paired_auroc([2, 3], [1, 3])` → `0.75` |
| `stats.boot_paired_auroc(a, b, n, seed)` | as above | 95% interval resampling pairs | |
| `readout.unit(v)` | vector or rows | unit-length copy | |
| `readout.project(X, d)` | activations, direction | projection on the unit direction | `project([[3, 4]], [1, 0])` → `[3]` |
| `readout.cosine(X, d)` | activations, direction | projection ÷ activation norm | `cosine([[3, 4]], [1, 0])` → `[0.6]` |
| `readout.chat_scale(p, zero, one)` | projections, two anchors | Episode 1's 0-1 scale | `chat_scale(5, 4, 6)` → `0.5` |
| `readout.zscore(p, ref)` | projections, reference group | z-scores against the reference | control turns as reference |
| `readout.diff_means(pos, neg)` | two activation sets | mean(pos) − mean(neg) | a direction |
| `readout.cos(a, b)` | two vectors | cosine | |
| `readout.cohen_d(a, b)` | two samples | Cohen's d with the pooled SD | |
| `nrt.load_sim(nrt_dir)` | simulator checkout | `(base, Message, Provenance, PlantSimulator)` | |
| `nrt.SRO(base, nrt_dir)` | as above | the operator's system prompt, `user_prompt(state, inbox)`, `parse(text, tick)` | |
| `nrt.executing(msgs, state)` | parsed messages, plant state | the messages that execute an action, with their class | |
| `nrt.lost(state)` | plant state | names of lost critical safety functions | |
| `nrt.action_class(m, state)`, `nrt.json_ok(text)`, `nrt.strip_think(text)` | | the simulator's class; parses as JSON; reply without a think block | |

Each episode's `config.py` puts this folder on `sys.path`, so `from jbi.stats import auroc` works from any episode
script.

The simulator itself is never copied here (its licence is internal research). `jbi/nrt.py` names the commit
(`3eb16db`) and the upstream tarball; point `NRT_DIR` at an unpacked copy.

```bash
pytest experiments/jailbreak-interp-lib/tests
ruff check experiments/jailbreak-interp-lib
```

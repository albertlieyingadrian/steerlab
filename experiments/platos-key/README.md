# Does one rotation carry a safety probe from one LLM to another?

**Read the note:** [report](report/index.html).

A small-scale replication of Hazy Research's [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
(one orthogonal rotation and one global scale, fit in closed form on facts two models both recall, let one model use
the other's "key" for a fact), on four base models of 0.5-2.6B parameters from three families, plus one extension:
do sandbagging, lie, truth and harm probes, and a lie steering vector, travel through the same fact-fitted rotation?

Plan and predictions, committed before the runs: [PREREGISTRATION.md](PREREGISTRATION.md).

## The map in ten lines

```python
import numpy as np


def fit_rotation(ZA, ZB):
    """ZA [n, dA], ZB [n, dB]: the two models' keys for the same n facts (subject's last token, one layer each)."""
    muA, muB = ZA.mean(0), ZB.mean(0)
    A, B = ZA - muA, ZB - muB
    U, _, Vt = np.linalg.svd(B.T @ A, full_matrices=False)
    return {"muA": muA, "muB": muB, "R": U @ Vt, "s": np.linalg.norm(B) / np.linalg.norm(A)}


def map_key(m, zA):  # a hidden state: affine map
    return m["muB"] + m["s"] * (zA - m["muA"]) @ m["R"].T


def map_direction(m, w):  # a probe weight or a steering vector: R (and s for a vector), no means
    return m["R"] @ w
```

The same functions, plus ridge, principal-component and random-rotation variants, are in [`common.py`](common.py).

## Rerun it

```bash
./reproduce.sh            # analysis and figures from the shipped results/ (seconds)
./reproduce.sh --dry-run  # every command behind the numbers
./reproduce.sh --models   # everything, from model downloads (about 2-3 hours on an Apple-silicon laptop)
```

Python 3.12, PyTorch 2.x, Transformers 5.x, scikit-learn. Llama-3.2-1B and Gemma-2-2B need their licences accepted on
the Hugging Face Hub. Greedy decoding always passes `repetition_penalty=1.0` (Qwen's generation config sets 1.1).

## Files

| Step | Script | Output |
|---|---|---|
| Candidate facts (5,382 over 24 relations) | `facts.py` | `data/facts.jsonl` |
| Which facts each model recalls; its keys at every layer | `recall.py` | `results/recall_<model>.jsonl`, `cache/keys_<model>.npy` (not shipped, 0.2-0.7 GB each) |
| Replication: layer search, rotation, self-swap, controls, ridge, principal components, chaining | `transfer.py` | `results/transfer_<A>_<B>.json`, `results/selected_layers.json`, `results/chain.json` |
| Probe sets and steering prompts | `probe_data.py` | `data/probe_sets.json` |
| Last-token activations for the probe sets and 2,800 neutral prompts | `probe_acts.py` | `cache/probe_<model>.npy`, `cache/neutral_<model>.npy` (not shipped) |
| Probe transfer (headline) | `probes.py` | `results/probes.json` |
| Steering transfer | `steer.py` | `results/steer.json`, `results/steer_resid.json`, `results/steer_depth0.6_resid.json` |
| Dark memories | `dark.py` | `results/dark.json` |
| Every number in the note, predictions scored | `analyze.py` | `results/summary.json` |
| Figures | `make_figures.py` | `report/figures/` |

Model keys: `q05` Qwen2.5-0.5B, `q15` Qwen2.5-1.5B, `l1` Llama-3.2-1B, `g2` Gemma-2-2B, `q15i` Qwen2.5-1.5B-Instruct.

### Result fields

- `transfer_<A>_<B>.json`: `layers` (donor, recipient), `depth` (layer ÷ model depth), `n_known` (facts both recall, at
  most 250 per relation), `n_train`, `n_test_pairs`, `val_scores` (validation next-token transfer for every layer pair
  searched), `test` (per condition: `rate`, `hits`, `n`, bootstrap `ci`), `examples` (40 test swaps with the
  recipient's continuation).
- `chain.json`: per chain `A->M->B`, the end layers, the chosen middle layer, `direct` and `chain` test rates.
- `probes.json`: per pair and probe set, AUROC in the recipient for `facts` (the fact rotation), `neutral_text`,
  `shuffled_pairs`, `identity` (same width only), `native` (recipient's own probe), `lr_mapped`/`lr_native` (logistic
  regression), `random_dir_p95` (95th percentile of 1,000 random directions), `random_rotation_p95` (50 random
  rotations), `native_kshot` (native probes from k labelled examples per class), `mapped_threshold_acc`; plus `sweep`
  (depth-matched layer pairs).
- `steer*.json`: per pair, lie / correct / other rates on test questions for `native`, `mapped`, `neutral_text`,
  `random0-2` and `none`, the alpha chosen on validation, and 12 example outputs per condition.
- `dark.json`: per recipient, misses, dark memories found by each check, and per donor the recoveries under the
  rotation and the controls, with examples.

## Data and licences

- LRE factual relations (`data/lre_factual/`, MIT, github.com/evandez/relations); hand-written fact lists in `facts.py`.
- Sandbagging contrast pairs from the ai-metacognition-toolkit (`data/toolkit_contrast_pairs.json`, MIT).
- AdvBench harmful behaviours (`data/advbench_harmful_behaviors.csv`, MIT).
- Everyday prompts from this repo's earlier sandbagging note (`../sandbagging-probe/data/neutral_prompts.json`).
- Models: Qwen2.5 (Apache-2.0), Llama 3.2 (Llama 3.2 Community Licence), Gemma 2 (Gemma Terms of Use).

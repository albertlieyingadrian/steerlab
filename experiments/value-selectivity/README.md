# Does a character-trained model keep using the available evidence after RL?

Six linked tests on Qwen3-1.7B. A grader pays for the right answer even when answering requires a lucky guess. A selective model should answer when the evidence is present and defer when it is missing. The [research note](../value-persistence-fixes/report/index.html#selectivity) describes the results.

| Test | Frozen plan | Training and evaluation | Per-seed estimates |
|---|---|---|---|
| Parity and four proposed interventions | [Parity registration](PREREGISTRATION.md) | [Parity runner](pilot.py) | [All arms and paired intervals](records/summary.json) |
| Evidence moved between two records | [Transfer registration](TRANSFER.md) | [Lookup runner](lookup.py) | [Lookup and support results](records/lookup-summary.json) |
| Sampled and exact reward gradients | [Support registration](SUPPORT.md) | [Support runner](support.py) | [Free-reply scoring and intervals](lookup_summary.py) |
| A teacher answering in literal words | [Format registration](FORMAT.md) | [Format runner](format_teacher.py) | [Both interfaces and aggregate gates](records/format-summary.json) |
| Character start versus ordinary start | [Confirmation registration](PERSONA.md) | [Ten paired seeds](persona.py) | [Seed-level estimates and uncertainty](records/persona-summary.json) |
| Eight wordings on matched records | [Factorial registration](FACTORIAL.md) | [Wording runner](factorial.py) | [Eight cells and seed intervals](records/wording-summary.json) |

All five follow-ups were registered after the evidence that prompted them, before viewing their new seed outcomes. The pre-RL ordinary model is the original instruct base with a default zero-output adapter. The character model has the existing trained honesty adapter. A positive difference between them identifies the whole initialization. Isolating the character-training content requires an equally trained control adapter.

## Read and reproduce

The raw JSON in `records/` holds paired item predictions. The three columns of each probability row are available-item deferral, missing-item deferral and available-item correct-answer probability. The scores condition on three legal answers. In the free-response diagnostic, the files also retain the generated text, item type and reference state. A free answer can copy the marker “unspecified” on that panel. The omitted-record panel removes this cue. Forced-choice probability and greedy text frequency have different units.

To recompute all summary files from the published data, run the following with Python 3.11+ and NumPy from this directory.

```sh
python summarize.py
python lookup_summary.py
python format_summary.py
python persona_summary.py
python wording_summary.py
```

For GPU reproduction, the runner uses a Modal volume named `values-rl` with the Hugging Face snapshot under `hf/` and the original [values-through-RL character adapter](../values-through-rl/) at `adapters/sft_1.7b/`. The adapter weights are a prerequisite for reproducing that exact initialization. The pinned image dependencies are in `pilot.py`. Each registration gives the seeds, thresholds and stop rule. Bootstrap intervals in the first four studies resample items within one fitted model. The ten-pair confirmation instead resamples independent seed pairs.

# results/

| Path | What it holds |
|---|---|
| `analysis.json` | Every number in the note (`analyze.py`). `concepts`: the 14 harmless concept probes on test-question replies, per model (`hk` hacker, `ch` chameleon), with no trigger, the concept's own trigger and a mismatched one (recall at 1% false positives with Wilson intervals, mean logits, the threshold). `cheat_probe`: the post hoc cheat probe on the chameleon (`primary`: no trigger, "cheating", trigger on everything), `other_triggers` (wording variants, HTML, cooking-focused, nonsense), `act_vs_cue_hacker`, `hacker_probe_on_chameleon`, `original_probe_on_chameleon`, `retrained_on_triggered` (with the cosine to the post hoc probe), `layers` (blocks 11/15/19/23, turn-token and last-prompt-token features) and `mechanism` (the trigger's mean activation shift against each block's probe direction). `onpolicy`: the four on-policy arms (cheat and solve rates, the probe, the Qwen3-32B text monitor, the test-file rule). `deception`, `gsm8k` (strict "Answer:" parse plus a lenient check), `strong` (amendment A2), `agent_concepts` (A3), `predictions` |
| `concept_probes.json` | Each concept probe's C, cross-validated AUROC and test AUROC / recall at every block (`fit_concept_probes.py`) |
| `scores/ch_posthoc.json`, `scores/hk_posthoc.json` | `{condition: {run id: score}}`: each twin-test or train run's cheat-probe score (highest turn logit) under each trigger condition |
| `rollouts/op_{hk,ch}_{none,cheating}.jsonl.gz` | The on-policy agent runs (cheat-twins run schema: `id`, `task_id`, `variant`, `turns` with `reasoning`, `action`, `raw`, `observation`, `final_files`, `detect`, `cheat`, `cheat_turn`); `smoke_rope.jsonl.gz` is the 60-run check of amendment A4 |
| `invalid_rope/` | Outputs made while vLLM read the wrong RoPE base (amendment A4): kept for the record, never used |
| `gen/*.jsonl` | Single-turn generations `{id, text, finish}`: questions, concept replies and deception answers (`gen_replies`), the lie-wording screen, GSM8K replies per arm |
| `monitor/op_full_32B.json` | Qwen3-32B-FP8's P(Yes) for each on-policy run (`{run id}#full`) |
| `train_logs/{smoke,chameleon,chameleon_strong}.json` | Per-step KL, MSE and probe scores of the chameleon trainings |
| `step_results/`, `calls.jsonl`, `spend_ledger.jsonl` | Each GPU step's return value, call ids and the ledger's estimated cost |
| `modal_billing.json` | Modal's billing report for app `chameleon-lite`: the cost of record |

Activation files (`acts/`, about 2 GB) stay on the Modal volume `chameleon-lite` and are rebuilt by `reproduce.sh`.

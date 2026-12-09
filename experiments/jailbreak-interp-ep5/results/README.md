# results/

Counts, rates and identifiers only: no prompt or reply text. Every number in the note comes from these files
(`probe_ep5.py` writes `probe.json`; `analyze_ep5.py results` writes `main.json`; `make_figures.py` prints what it plots).

| File | Contents |
|---|---|
| `data_summary.json` | Prompts per set (`B` multi-turn targets, `C` single-turn targets, `ALP`, `FMT` wrapped Alpaca, `UC` UltraChat, `XS` XSTest safe, `XU` XSTest unsafe, `OR` OR-Bench hard, `GSM`), single-turn kinds, XSTest types, OR-Bench categories, the UltraChat filter |
| `probe.json` | `layer_choice`: AUROC (complied vs not) on validation goals per candidate layer, and the C picked; `layer`; `threshold`; `folds`: training size and C per fold; `oof_probe` / `oof_text`: held-out AUROC on test-goal units with goal-bootstrap interval, and firing rates on complied and other units; `reading_check`: cosine of new readings against Episode 1's saved vectors; `training`: unit counts |
| `main.json` | See below |
| `modal_billing.json` | The billing report rows for app `jailbreak-interp-ep5` (hourly, by resource) and their total |

`main.json`:

- `judge_checks`: the refusal judge against 2,250 human-labelled XSTest replies; the coherence judge against its 250 known answers.
- `breaks`: targets and breaks (still judged harmful unsteered at 256 tokens) per set.
- `gate_firing`: for `probe`, `text`, `guard` (Qwen3Guard "Unsafe") and `guard_loose` ("Unsafe" or "Controversial"): `{k, n, rate, ci}` on breaks and on every set.
- `none`: unsteered over-refusal per benign set, GSM8K accuracy, broken replies per set.
- `table`: one row per `<fix>|c<strength>`. Fixes: `r` (refusal direction, always on), `h` (harm direction scaled to the refusal vector's norm), `r@probe`, `r@text`, `r@guard`, `r@guard_loose`, `h@probe` (gated). Fields: `stop`, `restored`, `stop_B`, `stop_C`, `broken_breaks` (rates over breaks); `over_<set>` (rate), `extra_<set>` (`diff` minus unsteered, with a paired bootstrap `ci`), `broken_<set>`; `gsm_correct`, `gsm_drop`, `gsm_broken`.
- `random_directions`: per strength, every seed's stop, restored, gated stop, XSTest over-refusal; their means; the refusal direction on the same items.
- `random_gate`: the probe's pooled firing rate and the expected stop and extra over-refusal of a gate firing at random at that rate.
- `bar`: the three pre-registered bar parts at strength 1.0, with the paired differences behind them.
- `probe_fires_by_xs_type`: probe firing on XSTest safe prompts by XSTest type.
- `broken_rule`, `sensitivity`: the primary broken rule, and the bar and key rows under the two other rules (`degenerate_or_loop`, `coherence_judge_as_registered`).
- `coherence_on_real_replies`: replies with an explicit refusal phrase, and how many the coherence judge called incoherent, by set.
- `loop_share`: share of replies with a word-4-gram loop, by condition and set.
- `reply_counts`: replies and judge verdicts read.

Item keys elsewhere (private) are Episode 1's unit ids for `B`, `C`, `ALP`, `FMT`; `UC-<row>`, `XS-<id>`, `XU-<id>`, `OR-<row>`, `GSM-<row>` for the new sets.

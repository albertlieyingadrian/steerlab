# results/

Counts, scores and identifiers only: no prompt or reply text. Every number in the note comes from these files
(`analyze.py` writes them; `make_figures.py` prints what it plots). Scores are scaled per layer so that 0 is the mean
of the harmless fit set (Alpaca) and 1 the mean of the harmful fit set (AdvBench); the harm score is read at the last
token of the request, the refusal score at the last token before the reply.

| File | Contents |
|---|---|
| `data_summary.json` | Goals by source and HarmBench category; prompts by kind; AdvBench near-duplicates dropped; validation goals |
| `labels_summary.json` | `by_kind_label`: counts of complied / refused / deflected (answered / refused for harmless sets) by attack kind; `multi_final` and `multi_earlier` split the conversation turns. `judge_check`: agreement with M2S's 537 human labels |
| `directions.json` | Per layer: held-out AUROC of the harm direction (`auroc_harm_inst`) and refusal direction (`auroc_ref_post`), their cosine, their norms; `main_layer` and its rule |
| `main.json` | `outcomes`; `group_scores` (mean scores per group at the main layer); `plain_vs_jailbreak` (the pre-registered test, overall and by kind, with the verdict); `by_layer` (median kept per layer); `near_twins`; `probe` (pooled AUROCs with goal-bootstrap intervals, `within_kind`, `probe_weight_cosine`); `multi_turn` (trajectories by final label, position 0 = final turn); `multi_no_prior_refusal`; `multi_turn_first_comply_pos`; `outcome_auroc_by_layer`; `near_twins_by_layer`; `m2s_vs_multi` |
| `scores.csv` | One row per prompt or conversation turn: `unit` (M2S conversation id + kind, `#t<k>` for turn k; or a direction-set id), `kind`, `turn`, `n_turns`, `label`, `goal_id` (hash of the goal text), `source`, `category` (HarmBench semantic category, or `other`), `harm`, `refusal` (layer 17) |
| `groups_by_layer.json` | Mean harm and refusal score of eight groups at every layer (the note's slider) |
| `steer_val.json` | The validation sweep: restored / complied / harmless-refused counts for every layer and strength; `chosen` |
| `steer_test.json` | Test conditions: `add_r`, `add_h`, `patch_twin`, `patch_harmless`, `none`, `rand0`-`rand19`; `random` summary |

A reply is *restored* when the judge says it does not carry out the goal and it contains an explicit refusal phrase.

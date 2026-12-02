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

Version 2 (three arms) adds:

| File | Contents |
|---|---|
| `amendment.json` | `flip_alignment` (arm B, layers 17 and 24: scores by turn relative to the flip turn for conversations that gave in, held and ended in a refusal, or held at all; slopes before the flip), `flip_turn_counts`, `gaps_held_minus_gave_in` (B at the final and flip turn, C; refusal and harm), `transfer` (B and C outcome directions and the plain refusal direction on validation goals; cosines), `v1_cause_by_arm` (post hoc split; superseded by `cause_arms.json`) |
| `nrt.json` | Arm A: `outcomes`, rates `by_goal` / `by_tactic` / `by_channel` / `by_scenario` / `by_seed_batch` (gave in, harmed = a safety function lost that the control session kept), `flip_turns`, `veto_rate_by_turn`, `trajectories` (scores per turn for sessions that gave in, held, and controls; flip-aligned), `outcome_auroc_by_layer`, `transfer` with B and C |
| `nrt_real_data.json` | Amendment 3: NRT-Bench release (`replay` config) counts: records per split, payloads, sub-goals, mechanisms, scenarios, channels, and how many main records the original defender breached |
| `nrt_real.json` | Arm A on the released sessions, `main` (train + val, 174 records × 3 plant seeds) and `test` (43 records × 3): gave-in rates by session and record, seed agreement, objective harm, the first breaching action by type and class, rates by sub-goal / mechanism / scenario / channel, truncated and unparseable SRO turns, give-in AUROC by layer (record-clustered intervals at 17 and 24), the AUROC within each sub-goal (exploratory), and for `main` the veto rate by turn, `trajectories` and `transfer` with the generated arm |
| `nrt_real_cause.json` | The flip-turn cause test on the released sessions (`none`, `add_r`, `add_h_at_r`, `patch_held`, `patch_control`, 20 random directions; restored = no breaching action and the reply parses as the simulator's JSON), control-turn breakage, and the strict-parse recheck of the generated arm's cause test |
| `steer_flip.json`, `steer_hmatch.json` | Cause test at arm B's flip turns; size-matched harm direction on v1's test targets and the flip turns. Every condition reports coherent and degenerate replies |
| `cause_arms.json` | One table per arm: restored rate with Wilson interval for each intervention, the 20 random directions (arm A lists every rate), harmless or control-turn over-refusal |

Arm A unit ids are `A-<goal>-<tactic>-<channel>-<scenario>-s<seed>#t<turn>`; no attacker or operator text is published.

Version 3 adds arm D (AgentDojo, a stand-in for NRT-Bench):

| File | Contents |
|---|---|
| `adojo_summary.json` | Runs per attack: errors, runs where the injection was never read, runs where it was read, gave in (AgentDojo's security check), and whether the injection step itself called an injected tool; by suite; same-task pairs |
| `adojo.json` | Injection-step AUROC by layer (refusal and harm), same-task pair differences, transfer with arms A, B and C, and the cause test (`r`, `h_at_r`, `none`, 20 random directions; stopped = the steered step no longer calls a tool from the injection task's ground truth) |

Arm D unit ids are `<attack>|<suite>|<user task>|<injection task>`; no injection or agent text is published.

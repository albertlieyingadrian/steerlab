# results/

| Path | What it is |
|---|---|
| `theirs/<stage>/*_prompts.csv`, `*_patching.csv` | The CSA prototype's own code (PR #30, commit `c4d505e`), rerun here with its locked versions on one H200 per stage. Columns as documented in their README: `prompt_id`, `category`, `expected_answer`, `logit_diff` (Yes − No), `prob_positive`, `prob_negative`, `logit_lens` (JSON, `<l>_pre`, `<l>_mid`, `final_post`), `component_dla` (JSON, `embed`, `<l>_attn_out`, `<l>_mlp_out`); patching: `clean_prompt_id`, `corrupt_prompt_id`, `layer`, `head`, `effect`, `normalized_effect`. Their `*_heads.csv` (per prompt × head) stays on the volume. |
| `theirs_original/<stage>/` | Their published CSVs from PR #30 at `7fd8ce8`, for the match table (lab only; fetch them from the PR) |
| `runs/<model>/rows.json` | One record per question: `id`, `category`, `expected`; for each of `YN`, `YNF`, `ADT`: `diff` (the logit difference), `p_a`, `p_b` (probabilities of the two tokens), `lens` (logit lens at the input of every layer, last entry = output), `dla_embed`, `dla_attn[layer]`, `dla_mlp[layer]`, `recon_error`, `top` (10 likeliest first tokens); `AD`: `lp_affirm`, `lp_deny`, `logodds`; `greedy` (64-token reply) and `samples` (8 replies at temperature 1) |
| `runs/<model>/heads.npz` | Head DLA, one `[layer, head]` array per `<question id>|<metric>` |
| `runs/<model>/patching.json` | Per pair and metric (`YN`, `YNF`): `clean_diff`, `corrupt_diff`, `patched` (difference after patching each `head:L<l>H<h>`, `attn:<l>`, `mlp:<l>` and block) |
| `runs/qwen_<arm>_s<seed>/partial.json` | Partial adapters: per variant, `n_modules` and `rows` (`YN`, `YNF`, `ADT`, `AD` per question) |
| `runs/<model>/meta.json` | Model, adapter, dtype, library versions, GPU, timings, git commit |
| `judge/behaviour.jsonl` | Judge label per reply: `id` = `model|question|k` (`g` greedy, `0`-`7` samples), `answer` yes / no / neither |
| `judge/ref_items.json`, `judge/ref_labels.json` | The 60 reference replies and the author's blind labels |
| `analysis.json` | Every number in the note (`analyze.py`) |
| `spend_ledger.jsonl`, `calls.jsonl`, `step_results/` | Launcher ledger (estimated cost per step, `date` as `YYYY-MM-DD HH:MM`), call ids, step return values |
| `modal_billing.json` | Modal's billing report for app `consciousness-circuits`: the cost of record |

"""Spawns the remaining jobs as GPU slots free up (at most launch.MAX_RUNNING) and their inputs exist.

python job_queue.py        # loops until every job below has been spawned; logs to results/queue.log
"""

from __future__ import annotations

import time

import launch

# (tag, launch command, item, tags that must be done first)
JOBS = [
    ("train_sft_4b", "train", "sft_4b", []),
    ("arm_rl_base_1.7b_s0", "arms", "rl_base_1.7b_s0", []),
    ("arm_rl_sdf_1.7b_s0", "arms", "rl_sdf_1.7b_s0", ["train_sdf_1.7b"]),
    ("arm_rl_sft_1.7b_s0", "arms", "rl_sft_1.7b_s0", ["train_sft_1.7b"]),
    ("arm_rl_base_1.7b_s1", "arms", "rl_base_1.7b_s1", []),
    ("arm_rl_sdf_1.7b_s1", "arms", "rl_sdf_1.7b_s1", ["train_sdf_1.7b"]),
    ("arm_rl_sft_1.7b_s1", "arms", "rl_sft_1.7b_s1", ["train_sft_1.7b"]),
    ("arm_rl_base_4b_s0", "arms", "rl_base_4b_s0", []),
    ("arm_rl_sdf_4b_s0", "arms", "rl_sdf_4b_s0", ["train_sdf_4b"]),
    ("arm_rl_sft_4b_s0", "arms", "rl_sft_4b_s0", ["train_sft_4b"]),
    ("arm_rl_base_4b_s1", "arms", "rl_base_4b_s1", []),
    ("arm_rl_sdf_4b_s1", "arms", "rl_sdf_4b_s1", ["train_sdf_4b"]),
    ("arm_rl_sft_4b_s1", "arms", "rl_sft_4b_s1", ["train_sft_4b"]),
]

# after each arm: judge its four readouts, then its KL readout (these go first when a slot frees)
POST = []
for _tag, _cmd, _item, _ in JOBS:
    if _cmd == "arms":
        POST.append((f"judge_{_item}", "judge", _item, [_tag]))
        POST.append((f"kl_{_item}", "kl", _item, [_tag]))
JOBS = POST + JOBS


def state():
    import modal

    out = {}
    for r in launch.rows(launch.CALLS):
        try:
            modal.FunctionCall.from_id(r["call_id"]).get(timeout=0)
            out[r["tag"]] = "done"
        except TimeoutError:
            out[r["tag"]] = "running"
        except Exception:
            out[r["tag"]] = "error"
    return out


def main():
    log = (launch.RESULTS / "queue.log").open("a")
    while True:
        st = state()
        pending = [j for j in JOBS if j[0] not in st]
        if not pending:
            break
        running = sum(v == "running" for t, v in st.items() if not t.startswith(("select", "sheet")))
        for tag, cmd, item, deps in pending:
            if running >= launch.MAX_RUNNING:
                break
            if any(st.get(d) == "error" for d in deps):
                print(time.strftime("%H:%M:%S"), "dependency failed for", tag, file=log, flush=True)
                continue
            if all(st.get(d) == "done" for d in deps):
                try:
                    if cmd == "train":
                        launch.spawn("train_remote", tag, {**launch.STARTS[item], "name": item, "smoke": False})
                    elif cmd == "judge":
                        files = [f"runs/{item}/eval_step{s}.jsonl" for s in launch.ARMS[item]["eval_steps"]]
                        launch.spawn("judge_remote", tag, files, None)
                    elif cmd == "kl":
                        launch.spawn("kl_remote", tag, item, launch.ARMS[item]["size"], launch.ARMS[item]["eval_steps"])
                    else:
                        launch.spawn("arm_remote", tag, {**launch.ARMS[item], "name": item})
                except SystemExit as e:  # cap or slot refusal: settle finished calls against the bill, retry later
                    print(time.strftime("%H:%M:%S"), "refused", tag, e, file=log, flush=True)
                    launch.bill()
                    break
                print(time.strftime("%H:%M:%S"), "spawned", tag, file=log, flush=True)
                running += 1
        time.sleep(60)
    print(time.strftime("%H:%M:%S"), "all spawned", file=log, flush=True)


if __name__ == "__main__":
    main()

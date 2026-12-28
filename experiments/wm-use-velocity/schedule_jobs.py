"""
Run the registered jobs on one Mac without swapping: trainings on the GPU (at most --gpu at once), each model's
evaluation on the CPU (at most --cpu at once, 2 threads each) as soon as its checkpoint exists.

    nohup .venv/bin/python experiments/wm-use-velocity/schedule_jobs.py --lambda-aux 0.1 --lambda-ic 1.0 &

Why: five evaluations on the GPU of a 24 GB desktop at once allocated 36.7 GB on a 24 GB machine and filled the swap
(see the execution log). A job whose results/eval_*.json already exists is skipped; a job whose checkpoint already
exists goes straight to evaluation. Logs: logs/wm-use-velocity/<world>_<arm>_s<seed>{,_eval}.log; a line per event in
logs/wm-use-velocity/schedule.log.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import time

import uvel as U

ROOT = U.HERE.parents[1]
LOGS = ROOT / "logs" / "wm-use-velocity"
PY = str(ROOT / ".venv" / "bin" / "python")


def say(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOGS / "schedule.log", "a") as f:
        f.write(line + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lambda-aux", type=float, required=True)
    ap.add_argument("--lambda-ic", type=float, required=True)
    ap.add_argument("--gpu", type=int, default=3)
    ap.add_argument("--cpu", type=int, default=3)
    ap.add_argument("--worlds", nargs="*", default=["base", "const"])
    ap.add_argument("--threads", type=int, default=2, help="threads per CPU evaluation")
    ap.add_argument(
        "--await",
        dest="awaiting",
        nargs="*",
        default=[],
        help="world_arm_seed keys still training elsewhere: evaluate each once its train_*.json appears; "
        "each counts against --gpu while it trains",
    )
    ap.add_argument("--skip", nargs="*", default=[], help="world_arm_seed keys being evaluated elsewhere: leave them")
    args = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    jobs = [(w, a, s) for w in args.worlds for s in U.SEEDS[w] for a in ("ic", "probe", "control")]
    train_q, eval_q, running = [], [], {}
    for w, a, s in jobs:
        if (U.RESULTS / f"eval_{w}_{a}_s{s}.json").exists() or f"{w}_{a}_{s}" in args.awaiting + args.skip:
            continue
        (eval_q if U.model_path(w, a, s).exists() else train_q).append((w, a, s))
    awaiting = [tuple(k.split("_")) for k in args.awaiting]
    awaiting = [(w, a, int(s)) for w, a, s in awaiting]
    say(f"start: {len(train_q)} to train, {len(eval_q)} to evaluate, awaiting {args.awaiting}")

    # cap every thread pool, not only torch's: numpy/sklearn BLAS otherwise starts one thread per core in each
    # evaluation, and seven evaluations drove the desktop's load to 61 on 10 cores
    def caps(n: int) -> dict[str, str]:
        names = ("UVEL_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        return {k: str(n) for k in names}

    env_cpu = {**os.environ, **caps(args.threads)}
    env_gpu = {**os.environ, **caps(1)}
    while train_q or eval_q or running or awaiting:
        for w, a, s in list(awaiting):
            if (U.RESULTS / f"train_{w}_{a}_s{s}.json").exists():
                awaiting.remove((w, a, s))
                eval_q.append((w, a, s))
                say(f"{w} {a} {s} finished training elsewhere")
        n_gpu = sum(1 for k in running if k[0] == "train") + len(awaiting)
        n_cpu = sum(1 for k in running if k[0] == "eval")
        while train_q and n_gpu < args.gpu:
            w, a, s = train_q.pop(0)
            extra = []
            if a != "control":
                extra += ["--lambda-aux", str(args.lambda_aux)]
            if a == "ic":
                extra += ["--lambda-ic", str(args.lambda_ic)]
            cmd = [PY, str(U.HERE / "train_arms.py"), "--world", w, "--arm", a, "--seed", str(s), *extra]
            with open(LOGS / f"{w}_{a}_s{s}.log", "w") as log:  # the child keeps its own copy of the file
                running[("train", w, a, s)] = subprocess.Popen(
                    cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env_gpu
                )
            say(f"train {w} {a} {s}: {' '.join(cmd[2:])}")
            n_gpu += 1
        while eval_q and n_cpu < args.cpu:
            w, a, s = eval_q.pop(0)
            cmd = [PY, str(U.HERE / "evaluate.py"), "--world", w, "--arm", a, "--seed", str(s), "--device", "cpu"]
            with open(LOGS / f"{w}_{a}_s{s}_eval.log", "w") as log:
                running[("eval", w, a, s)] = subprocess.Popen(
                    cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env_cpu
                )
            say(f"eval {w} {a} {s}")
            n_cpu += 1
        time.sleep(10)
        for key, proc in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            del running[key]
            kind, w, a, s = key
            say(f"{kind} {w} {a} {s} finished rc {rc}")
            if kind == "train" and rc == 0:
                eval_q.append((w, a, s))
    say("all done")


if __name__ == "__main__":
    main()

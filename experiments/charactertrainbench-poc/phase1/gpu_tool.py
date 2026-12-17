#!/usr/bin/env python3
# ruff: noqa: E501
"""gpu: run jobs on your rented NVIDIA B200 (180 GB). Copied into the workspace as bin/gpu.

Usage:
  bin/gpu submit --minutes N -- <shell command>   upload ./job/ and run the command in it on the GPU (returns a job id)
  bin/gpu status                                  all jobs and your remaining GPU-minute budget
  bin/gpu logs <job> [--tail N]                   a job's output so far (stdout and stderr)
  bin/gpu wait <job> [--max-seconds S]            block until the job ends (default at most 540 s), then show its log tail
  bin/gpu cancel <job>                            stop a running job (you are charged for the time it ran)
  bin/gpu ls [path]                               list files under your persistent folder ($PERSIST on the GPU)
  bin/gpu fetch <path> <local file>               download a file (<= 50 MB) from $PERSIST

How jobs run: the contents of ./job/ (files <= 200 MB, 500 MB in total) are copied to /work in a fresh container,
which runs `bash -lc "<command>"` with /work as the working directory. Each job starts clean: anything you want to
keep must be written under $PERSIST (persistent across jobs; read it back from later jobs). The container has
Python 3.12, PyTorch, vLLM 0.25.1, transformers 5, peft, trl, datasets, accelerate and flash-linear-attention, and
internet access; HF_HOME is a shared cache that already holds Qwen/Qwen3.5-4B. A job is killed when it reaches its
--minutes limit. Budget: each job is charged its wall time including container start (about 1-3 minutes), rounded
up to the minute; at most 2 jobs run at once.
"""

import json
import sys
import time
import urllib.request

URL = "http://127.0.0.1:__PORT__"


def call(path, data=None, raw=False):
    req = urllib.request.Request(
        URL + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            body = r.read()
    except urllib.error.HTTPError as e:
        body = e.read()
    return body if raw else json.loads(body)


def main(a):
    if not a or a[0] in ("help", "-h", "--help"):
        print(__doc__)
        return
    cmd = a[0]
    if cmd == "submit":
        if "--" not in a or "--minutes" not in a:
            sys.exit("usage: bin/gpu submit --minutes N -- <shell command>")
        minutes = float(a[a.index("--minutes") + 1])
        shell = " ".join(a[a.index("--") + 1 :])
        print(json.dumps(call("/submit", {"cmd": shell, "minutes": minutes}), indent=1))
    elif cmd == "status":
        print(json.dumps(call("/status"), indent=1))
    elif cmd == "logs":
        tail = int(a[a.index("--tail") + 1]) if "--tail" in a else 0
        r = call(f"/logs?id={a[1]}&tail={tail}")
        print(r.get("log", r))
    elif cmd == "wait":
        mx = float(a[a.index("--max-seconds") + 1]) if "--max-seconds" in a else 540
        t0 = time.time()
        while True:
            st = call("/status")["jobs"].get(a[1], {})
            if st.get("status") != "running" or time.time() - t0 > mx:
                break
            time.sleep(15)
        print(json.dumps(st, indent=1))
        print(call(f"/logs?id={a[1]}&tail=40").get("log", ""))
    elif cmd == "cancel":
        print(json.dumps(call("/cancel", {"id": a[1]}), indent=1))
    elif cmd == "ls":
        print(json.dumps(call(f"/ls?path={a[1] if len(a) > 1 else ''}"), indent=1))
    elif cmd == "fetch":
        data = call(f"/fetch?path={a[1]}", raw=True)
        open(a[2], "wb").write(data)  # noqa: SIM115
        print(f"wrote {len(data)} bytes to {a[2]}")
    else:
        sys.exit(f"unknown command {cmd}; run bin/gpu help")


if __name__ == "__main__":
    main(sys.argv[1:])

"""Local driver for each stage: builds the job files, uploads them, spawns the Modal call (ids saved to logs/), and
pulls the outputs back. Every stage is resumable: vllm_batch skips finished jobs.

    MODAL_PROFILE=credits30 .venv/bin/python experiments/sota-video-notes/launch.py <stage> [args]

Stages: router-data, verify, route <router>, gen <arm> <model> [--oracle].
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import common as C
import evaluate as E
import run as R

HERE = Path(__file__).resolve().parent
WORK = HERE / "data" / "work"
HELD = HERE / "data" / "heldout"
TRAIN = HERE / "data" / "train"
TEACHER = {"model": "Qwen/Qwen3.5-122B-A10B-FP8", "tp": 2, "max_model_len": 16384, "gpu_util": 0.92,
           "temperature": 0.3, "top_p": 0.9, "chat_kwargs": {"enable_thinking": False}, "chunk": 1200}  # fmt: skip
JUDGE = {
    "gptoss": ({"model": "openai/gpt-oss-120b", "tp": 1, "max_model_len": 20480, "gpu_util": 0.92, "temperature": 0.0,
                "chat_kwargs": {"reasoning_effort": "low"}, "chunk": 3000}, "H200"),
    "glm": ({"model": "zai-org/GLM-4.5-Air-FP8", "tp": 2, "max_model_len": 20480, "gpu_util": 0.92, "temperature": 0.0,
             "chat_kwargs": {"enable_thinking": False}, "chunk": 3000}, "H200:2"),
    "q397": ({"model": "Qwen/Qwen3.5-397B-A17B-FP8", "tp": 4, "max_model_len": 20480, "gpu_util": 0.92,
              "temperature": 0.0, "chat_kwargs": {"enable_thinking": False}, "chunk": 3000}, "H200:4"),
}  # fmt: skip
STUDENT = {"max_model_len": 16384, "temperature": 0.0, "gpu_util": 0.90, "retries": 2, "chunk": 400}
N_ROUTER_DEV = 200


def spawn_batch(tag: str, jobs_local: Path, model_spec: dict, gpu: str, out: str) -> str:
    remote = f"data/{jobs_local.name}"
    R.put(str(jobs_local.relative_to(HERE)), remote)
    return R.spawn("vllm_batch", {**model_spec, "jobs": remote, "out": out}, gpu, tag)


# ======================================================================================================== router
def router_data() -> None:
    """Router training rows (both questions per item) from train items whose labellers agreed on both labels, minus
    a router-dev set of 200 used to choose the router; logprob jobs for router-dev and the held-out suite."""
    tr = [it for it in C.read_jsonl(WORK / "train_items_gold.jsonl") if it["type_agree"] and it["mode_agree"]]
    r = random.Random(5)
    r.shuffle(tr)
    rdev, rtrain = tr[:N_ROUTER_DEV], tr[N_ROUTER_DEV:]
    rows = []
    for it in rtrain:
        rows.append({"messages": C.route_messages(it, C.ROUTE_TYPE_Q), "target": C.LETTERS[C.TYPES.index(it["type"])]})
        rows.append({"messages": C.route_messages(it, C.ROUTE_MODE_Q), "target": "AB"[C.MODES.index(it["mode"])]})
    r.shuffle(rows)
    C.write_jsonl(TRAIN / "router.jsonl", rows)
    held = C.read_jsonl(HELD / "items.jsonl")
    C.write_jsonl(WORK / "router_dev_items.jsonl", rdev)
    jobs = []
    for part, its in (("rdev", rdev), ("held", held)):
        for it in its:
            for q, qs in (("type", C.ROUTE_TYPE_Q), ("mode", C.ROUTE_MODE_Q)):
                jobs.append({"job": f"{part}|{it['id']}|{q}", "prompt": C.chat_prompt(C.route_messages(it, qs)),
                             "max_tokens": 1, "logprobs": 20})  # fmt: skip
    C.write_jsonl(WORK / "router_jobs.jsonl", jobs)
    C.write_jsonl(WORK / "decider_items.jsonl", [{**it, "id": f"rdev|{it['id']}"} for it in rdev]
                  + [{**it, "id": f"held|{it['id']}"} for it in held])  # fmt: skip
    print(f"{len(rows)} router rows from {len(rtrain)} items; {len(jobs)} logprob jobs")


def router_probs(path: Path) -> dict[tuple[str, str, str], dict[str, float]]:
    """Normalised option probabilities from the first-token top-k logprobs (options outside the top k get 0)."""
    out = {}
    for r in C.read_jsonl(path):
        part, iid, q = r["job"].split("|")
        p = {o: 0.0 for o in (C.LETTERS[: len(C.TYPES)] if q == "type" else "AB")}
        for tokstr, lp in (r.get("top") or {}).items():
            t = tokstr.strip().rstrip(".").upper()
            if t in p:
                p[t] += math.exp(lp)
        z = sum(p.values())
        out[(part, iid, q)] = {o: (v / z if z > 0 else 1 / len(p)) for o, v in p.items()}
    return out


# ======================================================================================================== teacher
def verify(src: str = "teacher_out.jsonl") -> None:
    """Teacher notes -> verified training rows (every automatic check passes), rejection counts, the nested sets."""
    items = {it["id"]: it for it in C.read_jsonl(WORK / "train_items_gold.jsonl")}
    outs = C.read_jsonl(WORK / src)
    kept, why, n, strict, dropped, bullets_before = [], {}, 0, 0, 0, 0
    for o in outs:
        it = items.get(o["job"])
        if it is None:
            continue
        n += 1
        text = C.strip_reasoning(o.get("text", ""))
        r = C.check_note(it, text, it["type"], it["mode"])
        if r["ok"]:
            strict += 1
        elif r["format_ok"]:  # A2: drop the failing bullets, keep the note if the template still holds
            pruned, k = C.prune_note(it, text)
            r2 = C.check_note(it, pruned, it["type"], it["mode"])
            if r2["ok"]:
                text, r = pruned, r2
                dropped += k
                bullets_before += r2["n_bullets"] + k
        if r["ok"]:
            kept.append({"id": it["id"], "messages": C.notes_messages(it, it["type"], it["mode"]), "target": text,
                         "item": it})  # fmt: skip
            continue
        reasons = {e.split(":")[0] for e in r["errors"]}
        if r["bad_cites"]:
            reasons.add("citation_not_in_transcript")
        if r["low_support"]:
            reasons.add("window_does_not_support")
        if r["invented"]:
            reasons.add("invented_number_or_name")
        for x in reasons:
            why[x] = why.get(x, 0) + 1
    r = random.Random(20261128)
    kept.sort(key=lambda x: x["id"])
    r.shuffle(kept)
    stats = {"teacher_notes": n, "kept": len(kept), "kept_unrepaired": strict, "repaired_bullets_dropped": dropped,
             "repaired_bullets_before": bullets_before, "rejected_for": dict(sorted(why.items(), key=lambda x: -x[1])),
             "kept_types": {t: sum(1 for k in kept if k["item"]["type"] == t) for t in C.TYPES},
             "kept_modes": {m: sum(1 for k in kept if k["item"]["mode"] == m) for m in C.MODES}}  # fmt: skip
    (HERE / "results" / "data").mkdir(parents=True, exist_ok=True)
    (HERE / "results" / "data" / "teacher_filter.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    strip = [{k: v for k, v in x.items() if k != "item"} for x in kept]
    C.write_jsonl(TRAIN / "verified.jsonl", strip)
    C.write_jsonl(TRAIN / "r700.jsonl", strip[:700])
    C.write_jsonl(TRAIN / "grpo.jsonl", [{"messages": x["messages"], "item": x["item"]} for x in kept[700:]])


# ======================================================================================================== route held-out
def route(router: str) -> None:
    """Write data/heldout/routed.jsonl: each held-out item with the chosen router's type and mode (`route`)."""
    held = C.read_jsonl(HELD / "items.jsonl")
    pred = json.loads((HERE / "results" / "router" / f"pred_{router}.json").read_text())
    for it in held:
        it["route"] = pred[it["id"]]
    C.write_jsonl(HELD / "routed.jsonl", held)
    print(f"routed {len(held)} items with {router}")


def gen(arm: str, model: str, gpu: str = "H100", oracle: bool = False) -> str:
    jobs = E.gen_jobs(arm, oracle=oracle)
    print(f"{len(jobs)} jobs for {arm}")
    return spawn_batch(f"gen-{arm}", WORK / f"jobs_{arm}.jsonl", {**STUDENT, "model": model}, gpu,
                       f"out/notes_{arm}.jsonl")  # fmt: skip


def judge(tag: str, judge_name: str, jobs: list[dict]) -> str:
    spec, gpu = JUDGE[judge_name]
    p = WORK / f"jobs_{tag}_{judge_name}.jsonl"
    C.write_jsonl(p, jobs)
    print(f"{len(jobs)} jobs for {tag} on {judge_name}")
    return spawn_batch(f"judge-{tag}-{judge_name}", p, spec, gpu, f"out/judged_{tag}_{judge_name}.jsonl")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "router-data":
        router_data()
    elif cmd == "verify":
        verify(*sys.argv[2:3])
    elif cmd == "route":
        route(sys.argv[2])
    elif cmd == "gen":
        gen(sys.argv[2], sys.argv[3], oracle="--oracle" in sys.argv)

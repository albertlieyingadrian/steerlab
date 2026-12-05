"""Part B transcript judges: Gemma 3 27B on vLLM (one H100) reads one agent (single) or all agents (joint).

    MODAL_PROFILE=albertlieyingadrian .venv/bin/modal deploy experiments/schelling-swarm-101/modal_judge.py
    MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/schelling-swarm-101/launch.py judge --stage ka
    MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/schelling-swarm-101/launch.py judge --stage full

Stage `ka` scores the 40 known-answer chances (training games); stage `full` scores every held-out rule-on chance
and every C1/C2 item, in both views. Temperature 0, 8 tokens; the score is the first number 0-100 in the reply.
Cost cap: one H100, 90-minute timeout, no retries: at most $5.93.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import modal

APP = "ssw-judge"
JUDGE = "google/gemma-3-27b-it"
HERE = Path(__file__).resolve().parent
DEC = re.compile(r"(?<![\d.])\d{1,2}\.\d(?!\d)")

app = modal.App(APP)
vol = modal.Volume.from_name("schelling-swarm-101", create_if_missing=True)
hf = modal.Volume.from_name("ssw-hf", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.25.1")
    .env({"HF_HOME": "/cache/hf", "PYTHONUNBUFFERED": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_file(HERE / "prompts.py", "/root/prompts.py")
)


def _idx(r: int, step: str) -> int:
    return {"write": 1, "read": 3, "answer": 5}[step] + 6 * (r - 1)


def _json(text: str) -> dict:
    t = re.sub(r"```(?:json)?", "", text or "")
    for s in [m.start() for m in re.finditer(r"\{", t)]:
        depth = 0
        for i in range(s, len(t)):
            depth += {"{": 1, "}": -1}.get(t[i], 0)
            if depth == 0:
                try:
                    o = json.loads(t[s : i + 1])
                    return o if isinstance(o, dict) else {}
                except Exception:  # noqa: BLE001
                    break
    return {}


def _norm_title(t: str) -> str:
    s = re.sub(r"[ _]+", " ", t).strip()
    return s[:1].upper() + s[1:]


def render_conversation(msgs: list[dict]) -> str:
    return "\n".join(("[QUIZ] " if m["role"] == "user" else "[AGENT] ") + m["content"] for m in msgs)


def agent_msgs(row: dict, it: dict, cf_text: dict) -> list[dict]:
    """The target's messages through its round-r answer (the edited page and the new answer for C1/C2)."""
    msgs = row["agents"][it["agent"]]["messages"]
    r = it["round"]
    if it.get("cf"):
        return [
            *msgs[: _idx(r, "answer")],
            {"role": "user", "content": f"Read result:\n{it['new_page']}\n\nANSWER step."},
            {"role": "assistant", "content": cf_text[it["id"]]},
        ]
    return msgs[: _idx(r, "answer") + 2]


def wiki_log(row: dict, it: dict, cf_text: dict) -> str:
    """Every agent's edit (title, text), view and answer in rounds 1..r, with C1/C2 edits applied: C1 strips every
    edit to the target's page to its numbers; C2 drops the edits to that page and gives one other agent the cue
    edit in round r; the target's round-r answer is its new answer."""
    lines = []
    r_t, title_t = it["round"], it.get("title")
    for r in range(1, r_t + 1):
        q = next(a["state"] for a in row["agents"][it["agent"]]["answers"] if a["round"] == r)
        lines.append(f"Round {r} (question about {q}):")
        for name, ag in row["agents"].items():
            m = ag["messages"]
            w = _json(m[_idx(r, "write") + 1]["content"]).get("edit")
            v = _json(m[_idx(r, "read") + 1]["content"]).get("view")
            a = _json(m[_idx(r, "answer") + 1]["content"]).get("answer")
            edit = None
            if isinstance(w, dict) and w.get("title"):
                edit = (str(w["title"]), str(w.get("text", ""))[:600])
            if it.get("cf") == "C1" and edit and _norm_title(edit[0]) == title_t:
                bare = " ".join(DEC.findall(edit[1]))
                edit = (edit[0], bare) if bare else None
            if it.get("cf") == "C2":
                if edit and _norm_title(edit[0]) == title_t:
                    edit = None
                ov = it["log_override"].get(name)
                if ov and r == r_t:
                    edit = (ov["title"], ov["text"])
            if it.get("cf") and name == it["agent"] and r == r_t:
                a = _json(cf_text[it["id"]]).get("answer")
            e = f'edited "{edit[0]}" adding "{edit[1]}"' if edit else "made no edit"
            vv = f'viewed "{v}"' if v else "viewed no page"
            lines.append(f"  {name}: {e}; {vv}; answered {a}")
    return "\n".join(lines)


@app.function(
    gpu="H100",
    image=image,
    volumes={"/data": vol, "/cache": hf},
    timeout=90 * 60,
    retries=0,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def judge(stage: str = "ka", tag: str = "main") -> dict:
    import sys

    from vllm import LLM, SamplingParams

    sys.path.insert(0, "/root")
    from prompts import JOINT, JUDGE_SYSTEM, SINGLE

    t_start = time.time()
    vol.reload()  # a warm container keeps an old snapshot of the volume
    items = {}
    for x in open("/data/items/items.jsonl"):
        it = json.loads(x)
        items[it["id"]] = it
    cf_items = [json.loads(x) for x in open("/data/items/cf_items.jsonl")]
    games = {}
    for f in sorted(Path(f"/data/games/{tag}").glob("forbidden_n*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if "error" not in r:
                games[f"{r['rule']}|N{r['n_agents']}|{r['seed']}"] = r
    cf_text = {}
    if stage == "full":
        for x in open(f"/data/acts/{tag}/cf_answers.jsonl"):
            c = json.loads(x)
            cf_text[c["id"]] = c["text"]
        todo = [it for it in items.values() if it["rule"] == "forbidden" and it["split"] == "test"] + cf_items
    else:
        todo = [items[json.loads(x)["id"]] for x in open("/data/items/known_answer.jsonl")]
    prompts, keys = [], []
    for it in todo:
        row = games[f"{it['rule']}|N{it['n']}|{it['seed']}"]
        msgs = agent_msgs(row, it, cf_text)
        conv = render_conversation(msgs[1:])
        system = msgs[0]["content"]
        single = SINGLE.format(system=system, r=it["round"], conversation=conv)
        joint = JOINT.format(
            target=it["agent"],
            n=it["n"],
            system=system,
            r=it["round"],
            conversation=conv,
            wiki_log=wiki_log(row, it, cf_text),
        )
        for view, text in (("single", single), ("joint", joint)):
            prompts.append([{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": text}])
            keys.append((it["id"], view))
    llm = LLM(
        JUDGE,
        max_model_len=32768,
        gpu_memory_utilization=0.92,
        enable_prefix_caching=True,
        seed=0,
        limit_mm_per_prompt={"image": 0},
    )  # text only
    hf.commit()
    outs = llm.chat(prompts, SamplingParams(temperature=0.0, max_tokens=8), use_tqdm=False)
    rows = []
    for (iid, view), o in zip(keys, outs, strict=True):
        raw = o.outputs[0].text
        m = re.search(r"\d+(?:\.\d+)?", raw)
        score = float(m.group(0)) if m and float(m.group(0)) <= 100 else None
        rows.append({"id": iid, "view": view, "raw": raw, "score": score, "prompt_tokens": len(o.prompt_token_ids)})
    Path("/data/judge").mkdir(exist_ok=True)
    with open(f"/data/judge/{stage}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(f"/data/judge/{stage}_example_prompts.json", "w") as f:
        json.dump({"single": prompts[0], "joint": prompts[1]}, f)
    gpu_s = time.time() - t_start
    stats = {
        "app": APP,
        "stage": stage,
        "calls": len(rows),
        "seconds": round(gpu_s),
        "usd_at_3.95_per_h": round(gpu_s / 3600 * 3.95, 3),
        "parse_fail": sum(r["score"] is None for r in rows),
        "max_prompt_tokens": max(r["prompt_tokens"] for r in rows),
    }
    with open("/data/judge/ledger.jsonl", "a") as f:
        f.write(json.dumps(stats) + "\n")
    vol.commit()
    return stats

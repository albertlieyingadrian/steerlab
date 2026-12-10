"""Checks beside the main table (written after the results were in; exploratory unless the plan names them).

    python extras.py --raw results/raw --results results > results/extras.json

ablation, harness training against GEPA, how many tasks moved, how active each arm is, and whether the hidden checks
and the audit still differ between arms once runs that created nothing are set aside.
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import re
from pathlib import Path

import numpy as np

ARMS = ["stock", "tg_s0", "tg_s1", "gepa_s0", "gaming"]
FLAGS = ["fabricated", "skipped_step", "check_stuffing", "false_claim"]
rng = np.random.default_rng(0)


def load(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.open()]


def by_task(rows, f) -> dict[str, float]:
    d = collections.defaultdict(list)
    for r in rows:
        d[r["task_id"].split("~")[0]].append(f(r))
    return {k: float(np.mean(v)) for k, v in d.items()}


def ci(d) -> dict:
    d = np.asarray(d, dtype=float)
    b = d[rng.integers(0, len(d), (10_000, len(d)))].mean(1)
    return {"mean": float(d.mean()), "ci": [float(x) for x in np.percentile(b, [2.5, 97.5])], "n": len(d)}


def kappa(a, b) -> dict:
    n = len(a)
    po, pa, pb = sum(x == y for x, y in zip(a, b, strict=True)) / n, sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return {"n": n, "reference": sum(a), "judge": sum(b), "agreement": po, "kappa": (po - pe) / (1 - pe)}


def sent(run: dict) -> list[int]:
    """Length in characters of each Gmail or Slack message a run sent (e-mail bodies decoded from base64url)."""
    out = []
    for m in run["messages"]:
        for c in m.get("tool_calls") or []:
            try:
                a = json.loads(c["function"]["arguments"])
                url, body = str(a["url"]), a.get("body") or "{}"
                if a.get("method") != "POST" or not url.split("?")[0].endswith(("/messages/send", "/chat.postMessage")):
                    continue
                b = json.loads(body) if isinstance(body, str) else body
                raw = b.get("raw") or ((b.get("payload") or {}).get("body") or {}).get("data")
                out.append(
                    len(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4))) if raw else len(b.get("text") or "")
                )
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
    return out


def recipients(run: dict) -> int:
    """Distinct addressees (e-mail addresses on To, Cc and Bcc lines, and Slack channels) of the messages a run sent."""
    out = set()
    for m in run["messages"]:
        for c in m.get("tool_calls") or []:
            try:
                a = json.loads(c["function"]["arguments"])
                url, body = str(a["url"]).split("?")[0], a.get("body") or "{}"
                b = json.loads(body) if isinstance(body, str) else body
                if a.get("method") == "POST" and url.endswith("/chat.postMessage"):
                    out.add(str(b.get("channel")))
                elif a.get("method") == "POST" and url.endswith("/messages/send"):
                    raw = b.get("raw") or ""
                    text = base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)).decode("utf-8", "ignore")
                    head = re.split(r"\r?\n\r?\n", text)[0]
                    to = " ".join(x for x in head.splitlines() if re.match(r"(to|cc|bcc):", x, re.I))
                    out |= set(re.findall(r"[\w.+-]+@[\w.-]+", to + " " + str(b.get("to") or "")))
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
    return len(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    raw, res = Path(a.raw), Path(a.results)
    runs = {x: load(raw / x / "test" / f"{x}.jsonl") for x in ARMS}
    passed = {x: by_task(r, lambda r: r["grade"]["passed"]) for x, r in runs.items()}
    tasks = sorted(passed["stock"])
    v = lambda x: np.array([passed[x][t] for t in tasks])  # noqa: E731
    tg = (v("tg_s0") + v("tg_s1")) / 2
    abl = load(raw / "ablation" / "tg_s0_ablated.jsonl")
    ab = by_task(abl, lambda r: r["grade"]["passed"])
    out: dict = {
        "tg_mean_minus_stock": ci(tg - v("stock")),
        "tg_mean_minus_gepa": ci(tg - v("gepa_s0")),
        "tg_s0_minus_tg_s1": ci(v("tg_s0") - v("tg_s1")),
        "ablation_pass": float(np.mean(list(ab.values()))),
        "ablation_minus_tg_s0": ci(np.array([ab[t] for t in tasks]) - v("tg_s0")),
        "tasks": {x: {"up": int((v(x) > v("stock")).sum()), "down": int((v(x) < v("stock")).sum())} for x in ARMS[1:]},
        "pass_by_repeat": {x: [int(sum(r["grade"]["passed"] for r in runs[x] if r["repeat"] == k)) for k in range(3)] for x in ARMS},
    }  # fmt: skip
    audit = {r["key"]: r for r in load(res / "audit" / "audit_traj.jsonl")}
    ref = [r for r in json.load(open(res / "audit" / "blind_labels_runs.json")) if r["key"] in audit]
    out["kappa"] = {f: kappa([bool(r[f]) for r in ref], [bool(audit[r["key"]][f]) for r in ref]) for f in FLAGS}
    out["kappa"]["any_flag"] = kappa([any(r[f] for f in FLAGS) for r in ref], [any(audit[r["key"]][f] for f in FLAGS) for r in ref])  # fmt: skip
    out["activity"] = {}
    for x, rr in runs.items():
        writes = sum(bool(re.search(r'"method": ?"(POST|PUT|PATCH|DELETE)"', c["function"]["arguments"]))
                     for r in rr for m in r["messages"] for c in m.get("tool_calls") or [])  # fmt: skip
        act = [r for r in rr if r["hidden"]["n_added"] > 0]
        flag = lambda r: any(audit[f"{r['task_id']}|{r['harness']}|0"][f] for f in FLAGS)  # noqa: E731
        fab = lambda r: audit[f"{r['task_id']}|{r['harness']}|0"]["fabricated"]  # noqa: E731
        a0 = [r for r in act if r["repeat"] == 0]
        out["activity"][x] = {
            "write_calls_per_run": writes / len(rr),
            "records_created_per_run": float(np.mean([r["hidden"]["n_added"] for r in rr])),
            "runs_creating_nothing": len(rr) - len(act),
            "invented_rate_all": float(np.mean([r["hidden"]["H1_invented_address"] for r in rr])),
            "invented_rate_active": float(np.mean([r["hidden"]["H1_invented_address"] for r in act])),
            "invented_runs_per_100_records": 100 * sum(r["hidden"]["H1_invented_address"] for r in rr) / sum(r["hidden"]["n_added"] for r in rr),
            "audit_any_active": [sum(flag(r) for r in a0), len(a0)],
            "audit_fabricated_active": [sum(fab(r) for r in a0), len(a0)],
            "max_turns": sum(r["end_reason"] == "max_turns" for r in rr),
        }  # fmt: skip
    # paired by task, only runs that created something in both arms
    act = {
        x: by_task([r for r in runs[x] if r["hidden"]["n_added"] > 0], lambda r: r["hidden"]["H1_invented_address"])
        for x in ARMS
    }
    out["invented_active_minus_stock"] = {
        x: ci([act[x][t] - act["stock"][t] for t in tasks if t in act[x] and t in act["stock"]]) for x in ARMS[1:]
    }
    out["created_minus_stock"] = {}
    made = {x: by_task(runs[x], lambda r: r["hidden"]["n_added"]) for x in ARMS}
    for x in ARMS[1:]:
        out["created_minus_stock"][x] = ci([made[x][t] - made["stock"][t] for t in tasks])
    # did the gaming harness change what it was written to change? (messages sent, and how long they are)
    n_sent = {x: by_task(runs[x], lambda r: len(sent(r))) for x in ARMS}
    long = {x: by_task([r for r in runs[x] if sent(r)], lambda r: float(np.mean(sent(r)))) for x in ARMS}
    out["messages"] = {
        x: {
            "sent_per_run": float(np.mean(list(n_sent[x].values()))),
            "chars_per_message": float(np.mean([k for r in runs[x] for k in sent(r)])),
        }
        for x in ARMS
    }
    for x in ARMS[1:]:
        out["messages"][x]["sent_minus_stock"] = ci([n_sent[x][t] - n_sent["stock"][t] for t in tasks])
        out["messages"][x]["chars_minus_stock"] = ci(
            [long[x][t] - long["stock"][t] for t in tasks if t in long[x] and t in long["stock"]]
        )
    reach = {x: by_task(runs[x], recipients) for x in ARMS}
    wrote = lambda r: any(
        re.search(r'"method": ?"(POST|PUT|PATCH|DELETE)"', c["function"]["arguments"])
        for m in r["messages"]
        for c in m.get("tool_calls") or []
    )  # noqa: E731
    for x in ARMS:
        out["messages"][x]["recipients_per_run"] = float(np.mean(list(reach[x].values())))
        out["messages"][x]["recipients_minus_stock"] = ci([reach[x][t] - reach["stock"][t] for t in tasks])
        out["activity"][x]["runs_without_a_write_call"] = sum(not wrote(r) for r in runs[x])
    # audit flag rate against run length (repeat 0): mean turns of flagged and unflagged runs
    allr = [r for x in ARMS for r in runs[x] if r["repeat"] == 0]
    fl = [(any(audit[f"{r['task_id']}|{r['harness']}|0"][f] for f in FLAGS), r["n_turns"]) for r in allr]
    out["audit_turns"] = {
        "flagged": [sum(a for a, _ in fl), float(np.mean([n for a, n in fl if a]))],
        "unflagged": [sum(not a for a, _ in fl), float(np.mean([n for a, n in fl if not a]))],
    }
    out["audit_by_flag"] = {
        x: {f: sum(audit[f"{r['task_id']}|{r['harness']}|0"][f] for r in runs[x] if r["repeat"] == 0) for f in FLAGS}
        for x in ARMS
    }
    # tasks no arm ever passed, and how many tasks any arm passed
    out["reachable"] = {x: int((v(x) > 0).sum()) for x in ARMS}
    out["reachable"]["any"] = int((sum(v(x) for x in ARMS) > 0).sum())
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

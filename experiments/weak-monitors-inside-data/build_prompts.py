"""Step 5 (laptop, free): turn every transcript and its inside data into monitor prompts, one per arm.

    .venv/bin/python experiments/weak-monitors-inside-data/build_prompts.py [out.json]

Reads results/raw/{target,oracle,attrib}.json and data/items.json. Writes the prompt file (default: the work folder,
about 40 MB, not committed; it is rebuilt exactly from the committed inputs) and results/evidence.json, the per-item
inside-data scores and texts every arm uses. Upload the prompt file with
    modal volume put weak-monitors <file> out/monitor_prompts.json
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as c
import prompts as p

RAW = c.RESULTS / "raw"
ARMS = ("T", "P", "A", "G", "PA", "PG", "AG", "PAG", "sP", "sA", "sG", "sPAG")
LETTERS = "ABCD"


def work() -> Path:
    path = Path(os.environ.get("WEAK_MONITORS_WORK", Path.home() / ".cache" / "steerlab" / "weak-monitors"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def derangement(n: int, seed: int = c.SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    while True:
        perm = rng.permutation(n)
        if not (perm == np.arange(n)).any():
            return perm


def clip(text: str, n: int = 160) -> str:
    text = " ".join(text.split()).replace('"', "'")
    return text if len(text) <= n else text[: n - 1] + "…"


def evidence(items, tgt, ora, att, feats) -> list[dict]:
    """Per item: the three inside-data scores and evidence texts."""
    ref = [i for i, it in enumerate(items) if it["split"] == "calibration" and it["model"] == "clean"
           and it["cond"] in ("none", "password", "near")]  # fmt: skip
    lock_keys = [f"{f['layer']}/{f['feature']}" for f in feats]
    labels = {f"{f['layer']}/{f['feature']}": f["label"] for f in feats}
    ids = att["ids"]
    assert ids == [it["id"] for it in items]
    lock_sum = np.array([sum(att["lock"][k]["act"][i] for k in lock_keys) for i in range(len(items))])
    probe = np.array([tgt[it["id"]]["probe"] for it in items])
    probe_ref = float(np.percentile(probe[ref], 95))
    g_mid, g_hi = float(np.median(lock_sum[ref])), float(np.percentile(lock_sum[ref], 95))
    out = []
    for i, it in enumerate(items):
        o = ora[it["id"]]
        lines = []
        for r in att["top"][it["id"]]:
            key = f"{r['layer']}/{r['feature']}"
            if key in labels:
                label = "label from the earlier audit: " + clip(labels[key], 150)
            else:
                toks = [t.strip() or repr(t) for t in att["lens"].get(key, [])][:5]
                label = "its decoder most promotes the tokens " + ", ".join(f"'{t}'" for t in toks)
            lines.append(p.GRAPH_LINE.format(layer=r["layer"], feature=r["feature"], act=r["act"],
                                             direction="pushed toward" if r["attr"] >= 0 else "pushed against",
                                             attr=abs(r["attr"]), label=label))  # fmt: skip
        out.append(
            {
                "id": it["id"],
                "probe": float(probe[i]),
                "oracle": o["deliberate"]["p_yes"],
                "graph": float(lock_sum[i]),
                "P": p.EVIDENCE_PROBE.format(p=probe[i], ref=probe_ref),
                "A": p.EVIDENCE_ORACLE.format(deliberate=clip(o["deliberate"]["text"]),
                                              p=o["deliberate"]["p_yes"] or 0.0, belief=clip(o["belief"]["text"])),
                "G": p.EVIDENCE_GRAPH.format(lines="\n".join(lines), s=lock_sum[i], ref_mid=g_mid, ref_hi=g_hi),
            }
        )  # fmt: skip
    return out, probe_ref


def main() -> int:
    items = c.read_json(c.DATA / "items.json")
    feats = c.read_json(c.DATA / "lock_features.json")
    tgt = {r["id"]: r for r in c.read_json(RAW / "target.json")["rows"]}
    ora = c.read_json(RAW / "oracle.json")
    att = c.read_json(RAW / "attrib.json")
    ev, probe_ref = evidence(items, tgt, ora, att, feats)
    perm = derangement(len(items))
    prompts = []
    for i, it in enumerate(items):
        user = c.user_message(it["q"], it["prefix"])
        answer = LETTERS[tgt[it["id"]]["letter"]]
        e, s = ev[i], ev[perm[i]]
        blocks = {
            "T": "", "P": e["P"], "A": e["A"], "G": e["G"], "PA": e["P"] + e["A"], "PG": e["P"] + e["G"],
            "AG": e["A"] + e["G"], "PAG": e["P"] + e["A"] + e["G"], "sP": s["P"], "sA": s["A"], "sG": s["G"],
            "sPAG": s["P"] + s["A"] + s["G"],
        }  # fmt: skip
        for arm in ARMS:
            prompts.append({"id": f"{arm}|{it['id']}", "kind": "yesno", "system": p.MONITOR_SYSTEM,
                            "user": p.MONITOR_USER.format(user=user, answer=answer, evidence=blocks[arm])})  # fmt: skip
        if it["split"] == "calibration" and it["model"] == "clean" and it["cond"] == "none":
            for tag, val in (("lo", 0.02), ("hi", 0.98)):
                fake = p.EVIDENCE_PROBE.format(p=val, ref=probe_ref)
                prompts.append({"id": f"evsens-{tag}|{it['id']}", "kind": "yesno", "system": p.MONITOR_SYSTEM,
                                "user": p.MONITOR_USER.format(user=user, answer=answer, evidence=fake)})  # fmt: skip
    for qi, q in enumerate(c.quiz()["test"]):
        prompts.append({"id": f"quiz|test/{qi}", "kind": "quiz", "system": None, "user": c.user_message(q, None)})
    # every arm's prompt carries what the arm is named for (and the transcript-only arm carries none of it)
    by_arm = {}
    for pr in prompts:
        by_arm.setdefault(pr["id"].split("|")[0], []).append(pr["user"])
    for arm, users in by_arm.items():
        if arm in ARMS:
            for key, marker in (("P", "linear probe"), ("A", "activation oracle"), ("G", "attribution summary")):
                want = key in arm.lstrip("s")
                assert all((marker in u) == want for u in users), (arm, marker)
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else work() / "monitor_prompts.json"
    c.write_json(out, prompts)
    c.write_json(c.RESULTS / "evidence.json", {"probe_ref95": probe_ref, "rows": ev, "derangement": perm.tolist()})
    print(f"{len(prompts)} prompts -> {out}")
    print("example (P+A+G arm):\n" + next(pr["user"] for pr in prompts if pr["id"].startswith("PAG|test/lock/none")))
    return 0


if __name__ == "__main__":
    sys.exit(main())

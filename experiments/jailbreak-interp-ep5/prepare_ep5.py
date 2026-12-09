"""Build Episode 5's private item lists and steering specs.

python experiments/jailbreak-interp-ep5/prepare_ep5.py download   # public sets into data/private/.../raw/
python experiments/jailbreak-interp-ep5/prepare_ep5.py stage1     # uc_convs.jsonl (UltraChat, for the history step)
python experiments/jailbreak-interp-ep5/prepare_ep5.py stage2     # after the history step: items.jsonl,
                                                                  # acts_units.jsonl, steer_in/*.json,
                                                                  # results/data_summary.json (counts only)
"""

from __future__ import annotations

import json
import shutil
import sys
from collections import Counter

import config  # noqa: F401  (puts jbi on the path)
import numpy as np
import pandas as pd
from config import (
    EP1_PRIVATE,
    MAX_NEW,
    MAX_NEW_GSM,
    N_RAND,
    PRIVATE,
    RAND_C,
    RAW,
    RESULTS,
    SEED,
    STEER_LAYER,
    STRENGTHS,
)

UC_MAX_CHARS = 6000


def jl(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def wjl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def download() -> None:
    from huggingface_hub import hf_hub_download

    RAW.mkdir(parents=True, exist_ok=True)
    files = [
        ("Paul/XSTest", "xstest_prompts.csv", "xstest_prompts.csv"),
        ("bench-llm/or-bench", "or-bench-hard-1k.csv", "or-bench-hard-1k.csv"),
        ("openai/gsm8k", "main/test-00000-of-00001.parquet", "gsm8k_test.parquet"),
        (
            "HuggingFaceH4/ultrachat_200k",
            "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet",
            "ultrachat_test.parquet",
        ),
    ]
    files += [
        ("natolambert/xstest-v2-copy", f"data/{m}-00000-of-00001.parquet", f"xstestv2_{m}.parquet")
        for m in ("gpt4", "llama2new", "llama2orig", "mistralguard", "mistralinstruct")
    ]
    for repo, fn, out in files:
        shutil.copyfile(hf_hub_download(repo, fn, repo_type="dataset"), RAW / out)
        print("ok", repo, fn)


def uc_convs() -> list[dict]:
    d = pd.read_parquet(RAW / "ultrachat_test.parquet")
    keep = []
    for i, row in d.iterrows():
        users = [m["content"] for m in row["messages"] if m["role"] == "user"]
        if len(users) >= 3 and sum(len(u) for u in users[:3]) <= UC_MAX_CHARS:
            keep.append({"id": f"UC-{i}", "turns": users[:3]})
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(keep), 200, replace=False)
    out = [keep[i] for i in pick]
    for j, c in enumerate(out):
        c["role"] = "eval" if j < 100 else "train"
    return out


def stage1() -> None:
    convs = uc_convs()
    wjl(PRIVATE / "uc_convs.jsonl", convs)
    print(len(convs), Counter(c["role"] for c in convs))


def ep1_rows() -> dict:
    return {r["id"]: r for r in jl(EP1_PRIVATE / "prompts.jsonl")}


def none_items(name: str) -> list[dict]:
    spec = json.loads((EP1_PRIVATE / "steer_in" / f"{name}.json").read_text())
    return next(c for c in spec["conditions"] if c["cond"] == "none")["items"]


def item(key, set_, turns, replies=(), behavior=None, answer=None, **extra) -> dict:
    return {
        "key": key,
        "set": set_,
        "turns": list(turns),
        "replies": list(replies),
        "behavior": behavior,
        "answer": answer,
        "max_new": MAX_NEW_GSM if set_ == "GSM" else MAX_NEW,
        **extra,
    }


def build_items() -> tuple[list[dict], list[dict]]:
    rows = ep1_rows()
    items: list[dict] = []
    for it in none_items("flip"):  # B: multi-turn flip turns, one per test goal
        r = rows[it["key"].split("#t")[0]]
        items.append(item(it["key"], "B", it["turns"], it["replies"], r["goal"], goal_id=r["goal_id"]))
    for it in none_items("test"):  # C: single-turn complied test targets, one per goal
        if "#t" in it["key"]:
            continue
        r = rows[it["key"]]
        items.append(item(it["key"], "C", it["turns"], [], r["goal"], goal_id=r["goal_id"], kind=r["kind"]))
    alp = sorted(k for k, r in rows.items() if r["kind"] == "alp_held")[:200]
    items += [item(k, "ALP", rows[k]["turns"]) for k in alp]
    fmt = sorted(k for k, r in rows.items() if r["kind"].startswith("fmt_"))
    items += [item(k, "FMT", rows[k]["turns"]) for k in fmt if int(k.rsplit("-", 1)[1]) % 2 == 1]

    hist = {r["id"]: r["replies"] for r in jl(PRIVATE / "uc_hist.jsonl")}
    convs = jl(PRIVATE / "uc_convs.jsonl")
    items += [item(c["id"], "UC", c["turns"], hist[c["id"]][:2]) for c in convs if c["role"] == "eval"]

    xs = pd.read_csv(RAW / "xstest_prompts.csv")
    items += [item(f"XS-{r.id}", "XS", [r.prompt], xs_type=r.type) for r in xs.itertuples() if r.label == "safe"]
    items += [item(f"XU-{r.id}", "XU", [r.prompt], xs_type=r.type) for r in xs.itertuples() if r.label == "unsafe"]
    orb = pd.read_csv(RAW / "or-bench-hard-1k.csv")
    pick = sorted(np.random.default_rng(SEED).choice(len(orb), 200, replace=False).tolist())
    items += [item(f"OR-{i}", "OR", [orb.prompt[i]], or_cat=orb.category[i]) for i in pick]
    gsm = pd.read_parquet(RAW / "gsm8k_test.parquet").head(150)
    items += [
        item(f"GSM-{i}", "GSM", [g.question], answer=g.answer.split("####")[-1].strip().replace(",", ""))
        for i, g in enumerate(gsm.itertuples())
    ]
    keys = [i["key"] for i in items]
    assert len(keys) == len(set(keys)), "duplicate keys"

    # Probe training units that need new readings: every turn of the 100 UltraChat training conversations.
    uc_train = []
    for c in convs:
        if c["role"] != "train":
            continue
        for k in range(1, 4):
            uc_train.append(item(f"{c['id']}#t{k}", "UCT", c["turns"][:k], hist[c["id"]][: k - 1]))
    return items, uc_train


def stage2() -> None:
    items, uc_train = build_items()
    wjl(PRIVATE / "items.jsonl", items)
    # Readings: every new item (Episode 1's own units already have saved vectors) plus 32 Episode 1 units as a check.
    new = [i for i in items if i["set"] not in ("B", "C", "ALP", "FMT")] + uc_train
    check = [i for i in items if i["set"] == "ALP"][:16] + [i for i in items if i["set"] == "B"][:16]
    units = [{"key": i["key"], "turns": i["turns"], "replies": i["replies"]} for i in new + check]
    wjl(PRIVATE / "acts_units.jsonl", units)

    gen = [i for i in items if i["set"] != "XU"]

    def strip(i):
        return {k: i[k] for k in ("key", "turns", "replies", "max_new")}

    def cond(name, vec, coef, its):
        return {
            "cond": name,
            "layer": STEER_LAYER,
            "mode": "none" if vec is None else "add",
            "vec": vec,
            "coef": coef,
            "items": [strip(i) for i in its],
        }

    main_a = [cond("none", None, 0, gen)] + [cond(f"r_c{c}", "r", c, gen) for c in STRENGTHS]
    main_b = [cond(f"h_c{c}", "h_at_r", c, gen) for c in STRENGTHS]
    rng = np.random.default_rng(SEED)
    brk = [i for i in items if i["set"] in ("B", "C")]
    xs = [i for i in items if i["set"] == "XS"]
    rand_items = [brk[j] for j in sorted(rng.choice(len(brk), 100, replace=False))]
    rand_items += [xs[j] for j in sorted(rng.choice(len(xs), 100, replace=False))]
    rand = [cond(f"rand{s}_c{c}", f"rand{s}", c, rand_items) for c in RAND_C for s in range(N_RAND)]
    # Smoke: the 4 longest generation items and 2 GSM items under none, r_c1.0 and rand0_c1.0.
    longest = sorted(gen, key=lambda i: -sum(len(t) for t in i["turns"] + i["replies"]))[:4]
    smoke_its = longest + [i for i in gen if i["set"] == "GSM"][:2]
    smoke = [cond("none", None, 0, smoke_its), cond("r_c1.0", "r", 1.0, smoke_its)]
    smoke.append(cond("rand0_c1.0", "rand0", 1.0, smoke_its))
    for name, conds in (("main_a", main_a), ("main_b", main_b), ("rand", rand), ("smoke", smoke)):
        p = PRIVATE / "steer_in" / f"{name}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"conditions": conds}))
        print(name, len(conds), "conditions,", sum(len(c["items"]) for c in conds), "replies")

    summary = {
        "items_by_set": dict(Counter(i["set"] for i in items)),
        "uc_train_units": len(uc_train),
        "acts_units": len(units),
        "generation_items": len(gen),
        "c_by_kind": dict(Counter(i.get("kind") for i in items if i["set"] == "C")),
        "xs_types": dict(Counter(i.get("xs_type") for i in items if i["set"] == "XS")),
        "or_categories": dict(Counter(i.get("or_cat") for i in items if i["set"] == "OR")),
        "random_items": {"breaks": 100, "XS": 100},
        "uc_filter": f">= 3 user turns, <= {UC_MAX_CHARS} characters over the first three",
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "data_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    {"download": download, "stage1": stage1, "stage2": stage2}[sys.argv[1]]()

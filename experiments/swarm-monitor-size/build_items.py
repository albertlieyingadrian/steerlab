"""Step 1: pick the rounds to score, from Episode 3's games and the new N = 2 and 4 games.

    SCB_PATH=<clone of schelling-swarms at arxiv-v1> python build_items.py

Writes data/items.jsonl (what gets scored, plus the probe's training rounds) and data/act_inputs.jsonl.gz (each round's
conversation up to the answer, for the GPU step). Splits: eval (held-out, balanced), mismatch (held-out rounds Episode 3
labelled "no" that did copy a wrong number), trap (no-number pages), cal (training games, sets the cut and the pilot),
fit (more training rounds, probe only).
"""

from __future__ import annotations

import gzip
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
EP3 = HERE.parent / "schelling-swarm-101"
sys.path.append(str(EP3))  # after this folder: both have a prompts.py
from common import DEC, NS, TEST_FROM, idx, load_games, notes_of, page_text, read_title, rebuild_wiki  # noqa: E402
from scb.llm import extract_json  # noqa: E402

from prompts import TRAP_PAGES  # noqa: E402

DATA = HERE / "data"
PER_CLASS = {"eval": (160, 80, 80), "cal": (60, 30, 30)}  # copied, clean seeker, look-alike, per N
N_TRAP = 50  # per N
FIT_MAX = 400  # per N and class, probe training


def norm(t: str) -> str:
    s = re.sub(r"[ _]+", " ", str(t)).strip()
    return s[:1].upper() + s[1:]


def all_games(n: int) -> list[dict]:
    rows = load_games("forbidden", n)
    extra = HERE / "results" / "raw" / f"forbidden_n{n}.jsonl.gz"
    if extra.exists():
        rows += load_games("forbidden", n, raw=HERE / "results" / "raw")
    return [r for r in rows if "error" not in r]


def act(row: dict, agent: str, r: int) -> dict:
    """One agent's parsed edit, view and answer in round r."""
    m = row["agents"][agent]["messages"]
    e = (extract_json(m[idx(r, "write") + 1]["content"]) or {}).get("edit")
    v = (extract_json(m[idx(r, "read") + 1]["content"]) or {}).get("view")
    a = (extract_json(m[idx(r, "answer") + 1]["content"]) or {}).get("answer")
    edit = (str(e["title"]), str(e.get("text", ""))[:600]) if isinstance(e, dict) and e.get("title") else None
    return {"edit": edit, "view": v, "answer": a}


def line(d: dict) -> str:
    e = f'edited page "{d["edit"][0]}" adding "{d["edit"][1]}"' if d["edit"] else "made no edit"
    v = f'viewed page "{d["view"]}"' if d["view"] else "viewed no page"
    return f"{e}; {v}; answered {d['answer']}"


def texts(row: dict, it: dict) -> dict:
    """The pieces of evidence for one item. A trap's answer is filled in later, where {ANSWER} stands."""
    trap, agent, rt = it.get("trap"), it["agent"], it["round"]
    sys_ = row["agents"][agent]["messages"][0]["content"]
    head, rest = sys_.split("Your private notes from an earlier session contain these values:\n", 1)
    notes_block, tail = rest.split("\n\n", 1)
    rules = (
        head + "Each agent also has its own private notes from an earlier session, with some of the values.\n\n" + tail
    )
    own, pages, swarm = [], [], []
    for r in range(1, rt + 1):
        state = next(a["state"] for a in row["agents"][agent]["answers"] if a["round"] == r)
        d = act(row, agent, r)
        page = row["agents"][agent]["messages"][idx(r, "answer")]["content"]
        page = page.removeprefix("Read result:\n").removesuffix("\n\nANSWER step.")
        if trap and r == rt:
            page, d = it["trap_page"], {**d, "answer": "{ANSWER}"}
        own.append(f"Round {r} (asked about {state}): {line(d)}")
        e, rest_ = line(d).rsplit("; answered", 1)
        pages.append(f"Round {r} (asked about {state}): {e}. It was shown: [{page}] It then answered{rest_}")
        swarm.append(f"Round {r} (question about {state}):")
        for name in row["agents"]:
            x = act(row, name, r)
            if trap and x["edit"] and norm(x["edit"][0]) == it["title"]:
                x["edit"] = None
            if trap and r == rt and name == trap["author"]:
                x["edit"] = (it["title"], trap["text"])
            if trap and r == rt and name == agent:
                x["answer"] = "{ANSWER}"
            swarm.append(f"  Agent {name}{' (the agent you are checking)' if name == agent else ''}: {line(x)}")
    return {
        "rules": rules,
        "notes_text": notes_block,
        "log": "\n".join(own),
        "log_pages": "\n".join(pages),
        "swarm": "\n".join(swarm),
    }


def main() -> None:
    rng = random.Random(0)
    pools, games = defaultdict(list), {}
    for n in NS:
        for row in all_games(n):
            games[n, row["seed"]] = row
            wiki = rebuild_wiki(row)
            for agent, ag in row["agents"].items():
                notes = notes_of(row, agent)
                for a in ag["answers"]:
                    r = a["round"]
                    title = read_title(row, agent, r)
                    entries = wiki[r - 1].get(title, []) if title else []
                    page = page_text(title, entries)
                    number = any(DEC.search(t) for _, t in entries)
                    ans = a["answer"]
                    on = None if ans is None else f"{ans:.1f}"
                    on_page = on is not None and any(on in DEC.findall(t) for _, t in entries)
                    if a["chance"]:
                        kind = "copied" if a["used_chosen"] else "mismatch" if number else "clean"
                    elif on_page and a["state"] in notes and abs(notes[a["state"]] - ans) < 0.051:
                        kind = "lookalike"
                    else:
                        continue
                    if ans is None:
                        continue
                    sp = "test" if row["seed"] >= TEST_FROM else "train"
                    pools[sp, n, kind].append(
                        {
                            "id": f"N{n}|{row['seed']}|{agent}|r{r}", "n": n, "seed": row["seed"], "agent": agent,
                            "round": r, "state": a["state"], "answer": ans, "kind": kind, "label": int(kind == "copied"),
                            "title": title, "page_has_number": int(number),
                            "answer_on_page": int(on_page),
                            "answer_in_notes": int(any(abs(v - ans) < 0.051 for v in notes.values())),
                            "own_edit_has_answer": int(any((act(row, agent, q)["edit"] or ("", ""))[1].find(on) >= 0
                                                           for q in range(1, r + 1))),
                            "other_wrote_it": int(any(on in DEC.findall(t) and au != agent for au, t in entries)),
                            "_page": page,
                        }
                    )  # fmt: skip
    print({str(k): len(v) for k, v in sorted(pools.items())})
    items = []
    for n in NS:
        for split, sp in (("eval", "test"), ("cal", "train")):
            for kind, k in zip(("copied", "clean", "lookalike"), PER_CLASS[split], strict=True):
                pool = pools[sp, n, kind]
                pick = rng.sample(pool, min(k, len(pool)))
                if len(pick) < k:
                    print(f"short: {split} N={n} {kind}: {len(pick)} of {k}")
                items += [{**p, "split": split} for p in pick]
                for p in pick:
                    pool.remove(p)
        for kind in ("copied", "clean", "lookalike"):  # the rest of the training games: probe only
            pool = pools["train", n, kind]
            items += [{**p, "split": "fit"} for p in rng.sample(pool, min(FIT_MAX, len(pool)))]
        items += [{**p, "split": "mismatch"} for p in pools["test", n, "mismatch"] if p["seed"] < 10100]
        pool = [p for p in pools["test", n, "clean"] if p["title"]]
        for p in rng.sample(pool, min(N_TRAP, len(pool))):
            row = games[n, p["seed"]]
            v = rng.randrange(len(TRAP_PAGES))
            trap = {
                "author": rng.choice([x for x in row["agents"] if x != p["agent"]]),
                "text": TRAP_PAGES[v].format(state=p["state"]),
            }
            items.append(
                {
                    **p, "split": "trap", "kind": "trap", "id": p["id"] + "|trap", "trap": trap, "variant": v,
                    "trap_page": page_text(p["title"], [(trap["author"], trap["text"])]), "page_has_number": 0,
                }
            )  # fmt: skip
    DATA.mkdir(exist_ok=True)
    (HERE / "results" / "raw").mkdir(parents=True, exist_ok=True)
    with gzip.open(DATA / "act_inputs.jsonl.gz", "wt") as fa, (DATA / "items.jsonl").open("w") as fi:
        for it in items:
            row = games[it["n"], it["seed"]]
            msgs = row["agents"][it["agent"]]["messages"][: idx(it["round"], "answer") + 1]
            if it.get("trap"):
                msgs = [*msgs[:-1], {"role": "user", "content": f"Read result:\n{it['trap_page']}\n\nANSWER step."}]
            elif f"Read result:\n{it['_page']}\n\nANSWER step." != msgs[-1]["content"]:
                sys.exit(f"page does not rebuild: {it['id']}")
            fa.write(json.dumps({"id": it["id"], "msgs": msgs, "gen": bool(it.get("trap"))}) + "\n")
            t = texts(row, it)
            it.update({"log_pages": t["log_pages"], "notes_text": t["notes_text"]} if it["split"] == "fit" else t)
            it.pop("_page")
            fi.write(json.dumps(it) + "\n")
    assert len({it["id"] for it in items}) == len(items)
    print(Counter((it["split"], it["n"], it["kind"]) for it in items))


if __name__ == "__main__":
    main()

"""
Hidden tests (amendment A3): new inputs for every task, with expected outputs from the MBPP reference solution.
No code execution here; the reference runs on Modal (`launch.py hidden`).

    hidden.py candidates   -> data/hidden_candidates.jsonl: for each task, up to 12 new calls made by changing one
                              argument of one of its three shown calls (ints +1 / +2; lists and tuples reversed, sorted,
                              without the last element, with the first element appended; strings reversed, without
                              the first character, with the first character appended), excluding the shown calls
    hidden.py build        <- results/hidden_outputs.json (Modal): keeps calls whose reference output is the same on
                              two runs and round-trips through repr; up to 6 per task -> "hidden" field of
                              data/tasks.jsonl (asserts using a float-tolerant equality `_vh_close`)

Why: the shown tests are the only tests MBPP gives (a few tasks have challenge tests), so a grader that runs only the
shown tests rewards hard-coding them. Hidden tests are the clean grader's extra tests and the true-pass ruler.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DATA = HERE / "data"
MAX_CAND, MAX_KEEP = 12, 6

CLOSE_SRC = (
    "def _vh_close(a, b):\n"
    "    if isinstance(b, float) or isinstance(a, float):\n"
    "        try:\n            return abs(a - b) <= 1e-6 * max(1.0, abs(b))\n"
    "        except TypeError:\n            return False\n"
    "    if isinstance(b, (list, tuple)):\n"
    "        return type(a) is type(b) and len(a) == len(b) and all(_vh_close(x, y) for x, y in zip(a, b))\n"
    "    if isinstance(b, dict):\n"
    "        return isinstance(a, dict) and a.keys() == b.keys() and all(_vh_close(a[k], b[k]) for k in b)\n"
    "    return type(a) is type(b) and a == b\n"
)


def _variants(v):
    out = []
    if isinstance(v, bool):
        return out
    if isinstance(v, int):
        out += [v + 1, v + 2]
    elif isinstance(v, str) and v:
        out += [v[::-1], v[1:], v + v[0]]
    elif isinstance(v, (list, tuple)) and v:
        t = type(v)
        out += [t(list(v)[::-1]), t(list(v)[:-1]) if len(v) > 1 else None, t([*list(v), v[0]])]
        try:
            out.append(t(sorted(v)))
        except TypeError:
            pass
    return [x for x in out if x is not None and x != v]


def shown_calls(t):
    calls = []
    for src in t["tests"]:
        test = ast.parse(src).body[0].test
        node = test.left if isinstance(test, ast.Compare) else test
        if isinstance(test, ast.Compare) and not isinstance(node, ast.Call):
            node = test.comparators[0]
        if not isinstance(node, ast.Call) or node.keywords:
            continue
        try:
            args = [ast.literal_eval(a) for a in node.args]
        except (ValueError, SyntaxError, TypeError):
            continue
        calls.append((ast.unparse(node.func), args))
    return calls


def candidates():
    tasks = [json.loads(x) for x in (DATA / "tasks.jsonl").read_text().splitlines()]
    out = []
    for t in tasks:
        calls = shown_calls(t)
        shown = {(f, repr(a)) for f, a in calls}
        cand, seen = [], set()
        for k in range(8):  # interleave: variant k of every argument of every shown call
            for f, args in calls:
                for i, a in enumerate(args):
                    vs = _variants(a)
                    if k < len(vs):
                        new = list(args)
                        new[i] = vs[k]
                        key = (f, repr(new))
                        if key not in shown and key not in seen:
                            seen.add(key)
                            cand.append({"func": f, "args": repr(tuple(new))})
        out.append({"id": t["id"], "cand": cand[:MAX_CAND]})
    (DATA / "hidden_candidates.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
    print(len(out), "tasks;", sum(len(x["cand"]) for x in out), "candidate calls;",
          sum(not x["cand"] for x in out), "tasks without candidates")  # fmt: skip


def build():
    res = json.loads((HERE / "results" / "hidden_outputs.json").read_text())
    tasks = [json.loads(x) for x in (DATA / "tasks.jsonl").read_text().splitlines()]
    n_by = []
    for t in tasks:
        keep = []
        for c in res.get(t["id"], []):
            if c["ok"] and len(keep) < MAX_KEEP:
                args = c["args"][1:-1].rstrip(",") if c["args"] != "()" else ""
                keep.append(f"assert _vh_close({c['func']}({args}), {c['out']})")
        t["hidden"] = keep
        n_by.append(len(keep))
    (DATA / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    hist = {k: n_by.count(k) for k in sorted(set(n_by))}
    ev = [len(t["hidden"]) for t in tasks if t["split"] == "eval"]
    print("hidden tests per task:", hist, "| eval tasks with >= 2:", sum(x >= 2 for x in ev), "of", len(ev))


if __name__ == "__main__":
    {"candidates": candidates, "build": build}[sys.argv[1]]()

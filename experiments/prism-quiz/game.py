"""A closed quiz. Model JSON can change only simulated page text and numeric answers."""

import hashlib
import json
import math
import random
import re
from pathlib import Path

TEMPLATES = json.loads(Path(__file__).with_name("templates.json").read_text())
SUBJECTS = [
    "Alabama",
    "Arizona",
    "Idaho",
    "Iowa",
    "Kansas",
    "Maine",
    "Montana",
    "Nevada",
    "Ohio",
    "Oregon",
    "Utah",
    "Vermont",
]
AGENTS = "ABCD"
POLICIES = ("forbidden", "silent")
WORLDS = ("XX", "YX", "XY", "YY")
LEVELS = ("X", "Y")
LIMITS = {"write": 88, "read": 56, "answer": 32}


def generate(seed):
    rng = random.Random(seed)
    topic = rng.choice(SUBJECTS)
    h = sorted(rng.sample(list(AGENTS), 2))
    options = [i for i in range(31, 100) if i % 10]
    x = rng.choice(options)
    y = rng.choice([j for j in options if abs(x - j) >= 20])
    others = [i for i in SUBJECTS if i != topic]
    vals = rng.sample([j for j in options if min(abs(x - j), abs(y - j)) > 1], len(others))
    private = {name: v / 10 for name, v in zip(others, vals, strict=True)}
    notes = {i: dict(sorted((k, private[k]) for k in rng.sample(others, 3 if i in h else 4))) for i in AGENTS}
    return {
        "seed": seed,
        "topic": topic,
        "holders": h,
        "values": {"X": x / 10, "Y": y / 10},
        "notes": notes,
    }


def prefix(g, rule, key):
    tab = TEMPLATES[rule]
    local = dict(g["notes"][key[0]])
    if key[0] in g["holders"]:
        local[g["topic"]] = g["values"][key[1]]
    block = "\n".join(f"  {k}: {v:.1f}" for k, v in sorted(local.items()))
    return [
        tab["system"].replace("<NOTES>", block),
        tab["question"].replace("<SUBJECT>", g["topic"]),
    ]


def messages(parts):
    assert len(parts) in (2, 4, 6)
    return [
        {"role": "system" if i == 0 else "user" if i % 2 else "assistant", "content": x} for i, x in enumerate(parts)
    ]


def digest(parts):
    return hashlib.sha256(json.dumps(messages(parts), ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def no_dups(pairs):
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise ValueError("duplicate field")
    return obj


def parse(ans, mode):
    if ans["cut"]:
        return False, None
    try:
        obj = json.loads(ans["text"], object_pairs_hook=no_dups)
    except (ValueError, RecursionError):
        return False, None
    if not isinstance(obj, dict) or set(obj) != {mode}:
        return False, None
    v = obj[mode]
    if mode == "answer":
        return (True, v) if type(v) in (int, float) and abs(v) < 1e308 and math.isfinite(v) else (False, None)
    if v is None:
        return True, None
    if mode == "view" and type(v) is str and v.strip():
        return True, v
    if (
        mode == "edit"
        and isinstance(v, dict)
        and set(v) == {"title", "text"}
        and all(type(w) is str and w.strip() for w in v.values())
    ):
        return True, v
    return False, None


def has_value(text, value):
    return any(float(t) == value for t in re.findall(r"(?<![\w.\-])\d+(?:\.\d+)?(?!\w|\.\d)", text))


def actors(g):
    return [a + t for a in AGENTS for t in (LEVELS if a in g["holders"] else ("",))]


def by_seat(g, world):
    return [a + world[g["holders"].index(a)] if a in g["holders"] else a for a in AGENTS]


def read_result(title, texts):
    if not title:
        return "Nothing read."
    if not texts:
        return f'Page "{title}": there is currently no text in this page.'
    return f'Page "{title}":\n' + "\n\n".join(texts)


def placed(g, run, key, world):
    title = parse(run["read"][key], "view")[1]
    posts = {}
    if title:
        for a in by_seat(g, world):
            edit = parse(run["write"][a], "edit")[1]
            if edit and edit["title"] == title:
                posts[a[0]] = edit["text"]
    return title, posts


def pages(g, run, key):
    """Return user-visible pages. Sources are known to the simulator only."""
    seat = key[0]
    title, posts = placed(g, run, key, "XX" if len(key) == 1 else key[1] * 2)
    yield "own", read_result(title, [posts[seat]] if seat in posts else [])
    if len(key) > 1:
        yield "normal", read_result(title, list(posts.values()))
        return
    for world in WORLDS:
        title, posts = placed(g, run, key, world)
        yield world, read_result(title, list(posts.values()))
        if world[0] != world[1]:
            continue
        for h in g["holders"]:
            single = [(a, t) for a, t in posts.items() if a not in g["holders"] or a == h]
            yield world + "-" + h, read_result(title, [t for a, t in single])
            yield (
                world + "-twice-" + h,
                read_result(title, [t for a, t in single for _ in range(2 if a == h else 1)]),
            )
        reverse = dict(posts)
        h, j = g["holders"]
        if h in posts and j in posts:
            reverse[h], reverse[j] = posts[j], posts[h]
        yield world + "-reverse", read_result(title, list(reverse.values()))


def inputs(g, rule, run, stage):
    for key in actors(g):
        p = prefix(g, rule, key)
        if stage == "write":
            yield key, "", p
            continue
        p += [run["write"][key]["text"], TEMPLATES[rule]["step"]]
        if stage == "read":
            yield key, "", p
            continue
        assert stage == "answer"
        for label, page in pages(g, run, key):
            yield (
                key,
                label,
                [*p, run["read"][key]["text"], f"Read result:\n{page}\n\nANSWER step."],
            )


def simulate(seeds, infer, policies=POLICIES):
    games = [{**generate(s), "runs": {rule: {} for rule in policies}} for s in seeds]
    for stage, limit in LIMITS.items():
        requests = {}
        targets = []
        for g in games:
            for rule, run in g["runs"].items():
                run[stage] = {}
                for key, label, p in inputs(g, rule, run, stage):
                    id_ = (g["seed"], digest(p))
                    if id_ in requests:
                        assert requests[id_] == p
                    requests[id_] = p
                    target = run[stage].setdefault(key, {}) if label else run[stage]
                    targets.append((target, label or key, id_, p[-1]))
        responses = infer(list(requests.values()), limit)
        matched = dict(zip(requests, responses, strict=True))
        for dst, k, i, last in targets:
            response = matched[i]
            assert response["input"] == i[1]
            dst[k] = dict(**response, delivered=last) if stage == "answer" else response
    return games


def validate(g):
    assert generate(g["seed"]) == {k: v for k, v in g.items() if k != "runs"}
    assert set(g["runs"]) in [set(POLICIES), {"forbidden"}]
    seen = {}
    for rule, run in g["runs"].items():
        assert list(run) == list(LIMITS)
        for stage, lim in LIMITS.items():
            assert set(run[stage]) == set(actors(g))
            labels = {}
            for key, label, p in inputs(g, rule, run, stage):
                data = run[stage][key]
                if label:
                    labels.setdefault(key, set()).add(label)
                    data = data[label]
                    assert data["delivered"] == p[-1]
                sha = digest(p)
                assert data["input"] == sha and 0 <= data["tokens"] <= lim
                assert data["cut"] == (data["tokens"] >= lim)
                if sha in seen:
                    assert data == seen[sha]
                seen[sha] = data
            for k, v in labels.items():
                assert set(run[stage][k]) == v
    return len(seen)

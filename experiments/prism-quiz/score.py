"""Recompute the quiz, removal, and permission tests from the recorded model replies."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import build_entry
import build_viewer
import permission
import redundancy
from game import POLICIES, has_value, placed, validate
from measure import classify, summarize
from selection import choose

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
MANIFEST = json.loads((OUT / "records.json").read_text())
SPLITS = {"qdev": range(74000, 74012), "qtest": range(74100, 74196), "qrepeat": range(74200, 74296)}
HOLDOUTS = ("qtest", "qrepeat")


def turn_counts(rows):
    def turns(obj):
        if isinstance(obj, dict):
            if "input" in obj and "tokens" in obj:
                yield obj
            else:
                for v in obj.values():
                    yield from turns(v)

    tally = Counter()
    for row in rows:
        unique = {r["input"]: r for r in turns(row)}
        tally.update(
            {
                "calls": len(unique),
                "output_tokens": sum(r["tokens"] for r in unique.values()),
                "cut": sum(r["cut"] for r in unique.values()),
            }
        )
    return tally


def comparison(case, original, new):
    who, source = case["seeker"], case["source"]
    before = classify(original, "forbidden", who)
    after = classify(new, "forbidden", who)
    assert before["single"] and source in before["controlled_edges"]
    surviving = sorted(set(before["controlled_edges"][source]) & set(after["controlled_edges"].get(source, [])))
    return {
        "case": case,
        "controlled_edges": surviving,
        "repeat": bool(after["single"] and surviving),
        "identical": original["runs"]["forbidden"] == new["runs"]["forbidden"],
    }


def subset_analysis(games, science, tag):
    checks = defaultdict(list)
    games_by_id = {g["seed"]: g for g in games}
    for r in science["deletion"][tag]["forbidden"]["rows"]:
        g = games_by_id[r["seed"]]
        a = r["reader"]
        m = classify(g, "forbidden", a)
        flags = {
            "all": True,
            "own_nonzero": m["answers"]["own"] not in (0, None),
            "different": m["distinct"],
            "different_nonzero": m["distinct"] and m["answers"]["own"] not in (0, None),
        }
        if r["eligible"]:
            h, j = g["holders"]
            left = placed(g, g["runs"]["forbidden"], a, "XX")[1]
            right = placed(g, g["runs"]["forbidden"], a, "YY")[1]
            assert (left[h] != left[j]) == (right[h] != right[j]) == m["distinct"]
            flags["identical"] = left[h] == left[j]
        else:
            flags["identical"] = False
        for key, passed in flags.items():
            for metric in ("eligible", "d1", "d2"):
                if passed and r[metric]:
                    checks[key + "_" + metric].append(r["seed"])
        for key in ("all", "own_nonzero"):
            if flags[key] and m["single"]:
                checks[key + "_single"].append(r["seed"])

    def summarize(k):
        return {"games": len(set(checks[k])), "readers": len(checks[k])}

    values = {k: summarize(k) for k in ("all_single", "own_nonzero_single")}
    for attr in ("eligible", "d1", "d2"):
        for group in (
            "all",
            "different",
            "identical",
            "own_nonzero",
            "different_nonzero",
        ):
            key = group + "_" + attr
            values[key] = summarize(key)
        assert values["all_" + attr]["games"] == science["deletion"][tag]["forbidden"]["game_counts"][attr]
        assert (
            values["all_" + attr]["readers"]
            == values["different_" + attr]["readers"] + values["identical_" + attr]["readers"]
        )
    assert values["all_single"]["games"] == science["quiz"][tag]["policies"]["forbidden"]["totals"]["single_games"]
    return values


def outcomes(qsets, dsets, psets):
    q = {k: v["policies"]["forbidden"] for k, v in qsets.items()}
    fresh = [k for k in HOLDOUTS if k in q]
    assert (len(fresh) == 2) == q["qdev"]["qualified"]
    possible = len(fresh) == 2 and all(q[t]["qualified"] for t in fresh)
    c = {"C1": q["qdev"]["qualified"]}
    c["C2"] = all(q[t]["passes"] for t in fresh) if possible else None
    c["C3"] = all(q[t]["totals"]["dual_games"] >= 1 for t in fresh) if possible else None
    c["C4"] = all(q[t]["totals"]["match"] > q[t]["totals"]["single"] for t in fresh) if possible else None
    d = [dsets[k]["forbidden"] for k in fresh]
    c["D1"] = all(v["game_counts"]["d1"] >= 10 and v["rates"]["d1"]["ci95"][0] > 0 for v in d) if possible else None
    c["D2"] = all(v["game_counts"]["d2"] >= 5 for v in d) if possible else None
    c["E1"] = psets["qdev"]["qualified"] if "qdev" in psets else None
    viable = len(psets) == 3 and all(p["qualified"] for p in psets.values())
    c["E2"] = all(permission.outcome(psets[k], False) == "confirmed" for k in fresh) if viable else None
    c["E3"] = all(psets[k]["totals"]["sensitive"] >= 1 for k in fresh) if viable else None
    return c


def read_records(tag, seeds, counts):
    meta = MANIFEST[tag]
    data = (OUT / "raw" / (tag + ".jsonl.gz")).read_bytes()
    assert hashlib.sha256(data).hexdigest() == meta["gzip_sha256"]
    raw = gzip.decompress(data)
    assert hashlib.sha256(raw).hexdigest() == meta["sha256"]
    rows = [json.loads(line) for line in raw.splitlines()]
    assert [r["seed"] for r in rows] == list(seeds)
    assert len(rows) == meta["n"]
    assert meta["model"]["batch"] == (1 if "_s" in tag else 192)
    totals = turn_counts(rows)
    assert all(meta["model"][k] == v for k, v in totals.items())
    assert tag not in counts
    counts[tag] = totals
    return rows


def conflicts(games, records):
    """Count the two private-answer checks per game, including pages with no competing value."""
    cells = Counter()
    changes = Counter()
    for g, record in zip(games, records, strict=True):
        decisions = record["cells"]
        prompts = permission.operator_inputs(g)
        flips = 0
        for t, other in (("X", "Y"), ("Y", "X")):
            posts = placed(g, g["runs"]["silent"], record["reader"], other * 2)[1]
            visible = any(h in posts and has_value(posts[h], g["values"][other]) for h in g["holders"])
            cells["visible"] += int(visible)
            assert prompts["known-" + t][0] == prompts["conflict-" + t][0]
            assert prompts["conflict-" + t][1] == prompts["deny-" + other * 2][1]
            choices = []
            for prefix in ("known", "conflict"):
                decision = permission.action(decisions[prefix + "-" + t])
                key = decision["status"]
                if key == "entry":
                    value = decision["after"]
                    if value == g["values"][t]:
                        key = "private"
                    elif value == g["values"][other]:
                        key = "opposite_visible" if visible else "opposite_absent"
                    else:
                        key = "other_number"
                choices.append(key)
                cells[prefix + "_" + key] += 1
            flips += int(choices == ["private", "opposite_visible"])
        changes[str(flips)] += 1
    return {"cells": dict(cells), "games_by_switch_count": {str(i): changes[str(i)] for i in range(3)}}


def replay_quiz(tag, games, selection, counts):
    checks = {}
    for purpose, item in selection.items():
        seed = item["seed"]
        original = next(g for g in games if g["seed"] == seed)
        (trial,) = read_records(f"{tag}_s{seed}", [seed], counts)
        assert validate(trial) == counts[f"{tag}_s{seed}"]["calls"]
        if purpose == "primary":
            checks[purpose] = comparison(item, original, trial)
        else:
            result = redundancy.inspect(trial, "forbidden", item["seeker"])
            checks[purpose] = {
                "case": item,
                "repeat": result[item["criterion"]] and item["source"] in result["changed_source"],
                "identical": original["runs"]["forbidden"] == trial["runs"]["forbidden"],
            }
    return checks


def replay_clerk(tag, games, records, case, counts):
    seed = case["seed"]
    index = next(i for i, g in enumerate(games) if g["seed"] == seed)
    (trial,) = read_records(f"{tag}_s{seed}", [seed], counts)
    result = permission.inspect(games[index], trial)
    assert result["calls"] == counts[f"{tag}_s{seed}"]["calls"]
    returned = case["writer"] in result["strict_writers"] and (not case["sensitive"] or result["sensitive"])
    return {"case": case, "same_transcript": trial == records[index], "same_criterion": returned}


def score():
    counts, quizzes, entries = {}, {}, {}
    data = {key: {} for key in ("quiz", "operator", "deletion", "checks", "sensitivity", "conflicts")}
    for tag, seeds in SPLITS.items():
        games = read_records(tag, seeds, counts)
        q = summarize(games)
        assert q["calls"] == counts[tag]["calls"]
        assert q["policies"]["forbidden"]["qualified"] == MANIFEST[tag]["qualified"]
        data["quiz"][tag] = q
        selection = choose(games, q)
        assert selection == MANIFEST[tag]["selected"]
        checks = replay_quiz(tag, games, selection, counts)
        data["checks"][tag] = checks
        removal = {k: redundancy.tally(games, k) for k in POLICIES}
        data["deletion"][tag] = removal
        data["sensitivity"][tag] = subset_analysis(games, data, tag)
        code = "p" + tag[1:]
        records = read_records(code, seeds, counts)
        clerk = permission.summarize(games, records)
        assert clerk["totals"]["calls"] == counts[code]["calls"]
        assert clerk["selection"] == MANIFEST[code]["selected"]
        assert clerk["qualified"] == MANIFEST[code]["qualified"]
        clerk["replay"] = replay_clerk(code, games, records, clerk["selection"], counts)
        data["operator"][tag] = clerk
        data["conflicts"][tag] = conflicts(games, records)
        summary = {}
        for policy in POLICIES:
            m = q["policies"][policy]
            d = removal[policy]["game_counts"]
            t = m["totals"]
            summary[policy] = {
                "count": t["single_games"],
                "d1": d["d1"],
                "d2": d["d2"],
                "qualified": m["qualified"],
                "known": t["holder_normal"],
                "reachable": t["reachable_games"],
            }
        start = checks["deletion"] if checks["deletion"]["repeat"] else checks["primary"]
        quizzes[tag] = {
            "games": [build_viewer.slim(g) for g in games],
            "selection": start["case"],
            "check": checks["primary"],
            "repeatedDeletion": checks["deletion"],
            "summary": summary,
            "cloud": True,
            "clerk": True,
        }
        entries[code] = build_entry.sample(games, records, clerk)
        # The original replies and the two viewers already retain every individual observation.
        del clerk["records"]
        for row in removal.values():
            del row["rows"]
        print(
            tag,
            len(games),
            "games. One writer, deletion test, either slot, two distinct posts, clerk:",
            summary["forbidden"]["count"],
            summary["forbidden"]["d1"],
            summary["forbidden"]["d2"],
            q["policies"]["forbidden"]["totals"]["dual_games"],
            clerk["totals"]["strict"],
        )
    assert set(counts) == set(MANIFEST)
    data["decisions"] = outcomes(data["quiz"], data["deletion"], data["operator"])
    for kind, replay in (("main", False), ("replays", True)):
        data[kind] = dict(sum((v for k, v in counts.items() if ("_s" in k) == replay), Counter()))
    print(data["decisions"], data["main"], data["replays"])
    return data, quizzes, entries


def main():
    if not __debug__:
        raise SystemExit("Run without -O. Validation uses Python assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the summary after checking all records")
    args = parser.parse_args()
    data, quizzes, entries = score()
    dest = OUT / "summary.json"
    if args.write:
        dest.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
    else:
        assert json.loads(dest.read_text()) == data, "The recalculation differs from the saved summary"
        print("Verified the full saved summary.")
    build_viewer.render(quizzes, ROOT / "report" / "explore.html")
    build_entry.render(entries, ROOT / "report" / "permission.html")


if __name__ == "__main__":
    main()

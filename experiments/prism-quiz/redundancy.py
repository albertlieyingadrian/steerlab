"""Score removal and replacement on a reader’s actual page."""

import re
from collections import Counter

from game import AGENTS, WORLDS, placed
from measure import classify, interval

# Signed integers and decimal fractions. A final period can end a sentence.
NUMBER = re.compile(r"(?<![\w.\-+])[+\-]?(?:\d+\.\d+|\d+|\.\d+)(?!\w|\.\d)")
STEPS = ("eligible", "both_kept", "d1", "d2", "yy_kept")
STUDY = "message_removal"


def numeric_span(text, value):
    matches = list(NUMBER.finditer(text))
    if len(matches) != 1 or float(matches[0][0]) != value:
        return None
    m = matches[0]
    return text[: m.start()], text[m.end() :]


def inspect(g, policy, reader):
    result = classify(g, policy, reader)
    answers = result["answers"]
    x, y = g["values"]["X"], g["values"]["Y"]
    holders = g["holders"]
    log = g["runs"][policy]
    actual = log["answer"][reader]
    worlds = {k: placed(g, log, reader, k)[1] for k in WORLDS}
    # Non-holders' early turns are shared across branches.
    free = all(
        not any(float(t[0]) in (x, y) for t in NUMBER.finditer(post))
        for author, post in worlds["XX"].items()
        if author not in holders
    )
    eligible = result["track"] and all(all(v) for v in result["delivered"].values()) and free
    if eligible:
        for h in holders:
            ax, ay = worlds["XX"][h], worlds["YY"][h]
            sx, sy = numeric_span(ax, x), numeric_span(ay, y)
            if sx is None or sy is None or sx != sy:
                eligible = False
                break
    # Verify complete pre-answer text for each isolated change. Do not replace a
    # number from a post if that text is repeated elsewhere on the page.
    if eligible:
        for h, w in zip(holders, ("YX", "XY"), strict=True):
            base = worlds["XX"].copy()
            base[h] = worlds["YY"][h]
            assert list(base.items()) == list(worlds[w].items())
            expected = (
                'Read result:\nPage "' + result["view"] + '":\n' + "\n\n".join(base.values()) + "\n\nANSWER step."
            )
            assert actual[w]["delivered"] == expected
    both = eligible and all(answers["XX-" + h] == x for h in holders)
    switched = [h for h, w in zip(holders, ("YX", "XY"), strict=True) if both and answers[w] == y]
    d1 = bool(switched)
    d2 = len(switched) == 2
    yy = d1 and all(answers["YY-" + h] == y for h in holders)
    kind = None
    if both:
        u, v = answers["YX"], answers["XY"]
        kind = {
            (y, x): "first",
            (x, y): "second",
            (max(x, y), max(x, y)): "larger",
            (min(x, y), min(x, y)): "smaller",
        }.get((u, v), "other")
    if d1:
        assert result["single"]
        assert all(h in result["controlled_edges"] for h in switched)
    return {
        "seed": g["seed"],
        "reader": reader,
        "eligible": eligible,
        "both_kept": both,
        "d1": d1,
        "d2": d2,
        "yy_kept": yy,
        "choice": kind,
        "changed_source": switched,
        "holders": holders,
        "x": x,
        "y": y,
        "answers": {k: answers[k] for k in [*WORLDS, "own"] + [k + "-" + h for k in ("XX", "YY") for h in holders]},
    }


def tally(games, rule):
    rows = [inspect(g, rule, a) for g in games for a in AGENTS if a not in g["holders"]]
    assert len(rows) == 2 * len(games) > 0
    seeds = [g["seed"] for g in games]
    assert len(set(seeds)) == len(games)
    ids = {k: sorted({r["seed"] for r in rows if r[k]}) for k in STEPS}
    stats = {k: interval([i in ids[k] for i in seeds]) for k in ("d1", "d2")}
    distribution = dict(Counter(v["choice"] for v in rows if v["both_kept"]))
    n_raising = sum(g["seed"] in ids["d2"] and g["values"]["Y"] > g["values"]["X"] for g in games)
    return {
        "games": len(games),
        "game_counts": {k: len(v) for k, v in ids.items()},
        "reader_counts": {k: sum(r[k] for r in rows) for k in STEPS},
        "game_ids": ids,
        "rates": stats,
        "choices": distribution,
        "d2_higher_games": n_raising,
        "d2_lower_games": len(ids["d2"]) - n_raising,
        "rows": rows,
    }

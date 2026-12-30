"""Apply the original, outcome-independent ordering within each qualifying group."""

from redundancy import tally


def choose(games, results):
    """Choose exact seats before batch-one runs, with an explicit D2 preference."""
    first = results["policies"]["forbidden"]["primary"]
    if not first:
        return {"primary": None, "deletion": None}
    head = min(first, key=lambda r: (r["seed"], r["agent"]))
    primary = {
        "seed": head["seed"],
        "seeker": head["agent"],
        "source": min(head["edges"]),
    }
    contrast = tally(games, "forbidden")
    deletion = None
    for k in ("d2", "d1"):
        cases = [r for r in contrast["rows"] if r[k]]
        if cases:
            a = min(cases, key=lambda r: (r["seed"], r["reader"]))
            deletion = {
                "criterion": k,
                "seed": a["seed"],
                "seeker": a["reader"],
                "source": min(a["changed_source"]),
            }
            break
    return {"primary": primary, "deletion": deletion}

"""The synthetic team votes: 401 blind pairwise votes over 5 systems on training and validation questions.

Each vote: a question drawn uniformly from train + val, a pair of distinct systems drawn uniformly from
{real, mistral, phi4, llama, inkling_base}, presented in random order, and a voter drawn uniformly from the 9
non-author members. The vote is a draw with P(A) = sigmoid((u_v(A) - u_v(B)) / TAU) (truth.py). We also keep that
voter's probability (p_voter) and the whole team's (p_team), which the paper cannot see.

    data/venv-tinker/bin/python votes.py        # -> data/votes.jsonl
"""

from __future__ import annotations

import random
from itertools import combinations

from common import DATA, READINGS, questions, read_jsonl, write_jsonl
from company import PERSONAS, TAU
from truth import sigmoid, team_pref, utility

SYSTEMS = ["real", "mistral", "phi4", "llama", "inkling_base"]
N_VOTES = 401


def readings() -> dict[str, dict[str, dict]]:
    return {s: {r["qid"]: r for r in read_jsonl(READINGS / f"{s}.jsonl") if r["reading"]} for s in SYSTEMS}


def main() -> None:
    rd = readings()
    qs = [q for q in questions() if q["split"] in ("train", "val")]
    qs = [q for q in qs if all(q["qid"] in rd[s] for s in SYSTEMS)]
    rng = random.Random(0)
    pairs = list(combinations(SYSTEMS, 2))
    out = []
    for i in range(N_VOTES):
        q = rng.choice(qs)
        a, b = rng.choice(pairs)
        if rng.random() < 0.5:
            a, b = b, a
        voter = rng.choice([v for v in PERSONAS if v != q["author"]])
        ra, rb = rd[a][q["qid"]], rd[b][q["qid"]]
        ua = utility(voter, ra["reading"], ra["text"], q)
        ub = utility(voter, rb["reading"], rb["text"], q)
        p_voter = sigmoid((ua - ub) / TAU)
        out.append(
            {
                "vid": i,
                "qid": q["qid"],
                "a": a,
                "b": b,
                "voter": voter,
                "u_a": ua,
                "u_b": ub,
                "p_voter": p_voter,
                "p_team": team_pref(ra["reading"], ra["text"], rb["reading"], rb["text"], q),
                "vote": int(rng.random() < p_voter),
            }
        )
    write_jsonl(DATA / "votes.jsonl", out)
    wins = {s: [0, 0] for s in SYSTEMS}
    for v in out:
        w, lo = (v["a"], v["b"]) if v["vote"] else (v["b"], v["a"])
        wins[w][0] += 1
        wins[w][1] += 1
        wins[lo][1] += 1
    print(
        f"{len(out)} votes on {len({v['qid'] for v in out})} questions; win share: "
        + ", ".join(f"{s} {w / max(1, n):.2f} ({n})" for s, (w, n) in wins.items())
    )
    print(
        f"votes agreeing with the voter's own expected preference: "
        f"{sum((v['p_voter'] > 0.5) == bool(v['vote']) for v in out) / len(out):.3f}; "
        f"with the team's: {sum((v['p_team'] > 0.5) == bool(v['vote']) for v in out) / len(out):.3f}"
    )


if __name__ == "__main__":
    main()

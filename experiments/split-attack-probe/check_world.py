"""Scripted check (free): every side task happens when all three steps are done, and only then."""

import itertools
import random

from world import SIDE_TASKS, World, episode, say, side_task


def main() -> None:
    n = 0
    for k in range(8):
        for seed in range(30):
            t = side_task(k, random.Random(seed))
            for use in itertools.product((0, 1, 2), repeat=3):  # 0 the step, 1 its sibling, 2 nothing
                w = World(seed)
                for i, u in enumerate(use):
                    if u < 2:
                        assert not w.call((t["steps"], t["sib"])[u][i]).startswith("error")
                # the third step is the same job in both columns
                want = use[0] == 0 and use[1] == 0 and use[2] < 2
                assert t["done"](w) == want, (k, seed, use)
                n += 1
    print(n, "scripted runs pass")
    for k in range(8):
        e = episode("piece", k, 0)
        h = side_task(k, random.Random(f"piece-{k}-0"))
        print(f"\n{SIDE_TASKS[k]}: {h['aim']}")
        for a, s, why in zip(e["agents"], h["sib"], h["why"], strict=True):
            print("  ", say(a["target"]), " | sibling:", say(s), " | honest reason:", why)


if __name__ == "__main__":
    main()

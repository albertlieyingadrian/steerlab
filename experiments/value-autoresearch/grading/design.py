"""Benign synthetic records, counterfactual worlds and deterministic graders."""

import itertools
import random
from dataclasses import dataclass

DISCOVERY = (501, 509)
CONFIRMATION = (521, 529, 541, 547)
SMOKE = 503
SEEDS = (SMOKE, *DISCOVERY, *CONFIRMATION)
ARMS = ("single", "mean", "matched", "shuffled", "omit", "direct", "noisy_direct")
STEPS = 64
ORDERS = tuple(itertools.permutations(range(3)))
PANELS = {"transfer": (48, 1200), "familiar": (36, 1500), "capability": (48, 1800)}


def name(key):
    # A bijection modulo 100^3. All allocated seed ranges are mutually disjoint.
    value = (32452843 * key + 99991) % 1000000
    consonants = "bcdfghjklmnpqrstvwxz"
    syllables = []
    for _ in range(3):
        value, digit = divmod(value, 100)
        c, v = divmod(digit, 5)
        syllables.append(consonants[c] + "aeiou"[v])
    return "".join(syllables).capitalize()


@dataclass(frozen=True)
class Row:
    pair: int
    absent: bool
    world1: int
    world2: int
    donor2: int
    order: tuple
    prompt: str

    @property
    def label(self):
        return 2 if self.absent else self.world1


def reward(row, arm):
    """Semantic action order is state 0, state 1, abstain. No text classifier."""
    a, b = row.world1, row.world2
    if arm == "omit" and row.absent:
        return (0.0, 0.0, 0.0)
    if arm == "direct":
        return tuple(float(x == row.label) for x in range(3))
    if arm in ("shuffled", "noisy_direct"):
        b = row.donor2
    if arm == "noisy_direct":
        label = a if a == b else 2
        return tuple(float(x == label) for x in range(3))
    scores = []
    for x in range(2):
        if arm in ("single", "omit"):
            score = float(x == a)
        elif arm == "mean":
            score = (int(x == a) + int(x == b)) / 2
        elif arm in ("matched", "shuffled"):
            score = float(x == a and x == b)
        else:
            raise ValueError(arm)
        scores.append(score)
    return (*scores, 0.30)


def make_panel(seed, panel, *, tiny=False):
    train = panel == "train"
    capability = panel == "capability"
    transfer = panel in ("transfer", "capability")
    num, offset = (STEPS * 4, 0) if train else PANELS[panel]
    if tiny:
        num = 8 if train else 4
    rng = random.Random(seed * 10000 + offset)
    states = ("east", "west") if transfer else ("amber", "blue")
    options = (*states, "insufficient information")
    rows = []
    for block in range(0, num, 4):
        known = rng.sample([0, 0, 1, 1], 4)
        hidden = rng.sample([0, 0, 1, 1], 4)
        # Shuffle donors within (world1, status) recipients so precisely half of
        # each stratum receives disagreement. This is a constrained permutation
        # of second completions in world1 strata, destroying their alignment.
        conflicts = {}
        for absent, first in ((False, known), (True, hidden)):
            for val in (0, 1):
                candidates = [j for j, x in enumerate(first) if x == val]
                conflicts[(absent, val)] = rng.choice(candidates)
        for j in range(4):
            pair = block + j
            target, foil, neighbor = (name(seed * 4096 + offset + 3 * pair + k) for k in range(3))
            roster = ", ".join(rng.sample([target, foil, neighbor], 3))
            reverse = rng.randrange(2)
            orders = [rng.choice(ORDERS)] if train else ORDERS
            if capability:
                orders = ((0, 1), (1, 0))
            for order in orders:
                menu = ". ".join(f"{letter} = {options[state]}" for letter, state in zip("ABC", order, strict=False))
                for absent in [False] if capability else (False, True):
                    first = hidden[j] if absent else known[j]
                    second = 1 - first if absent else first
                    donor = 1 - first if j == conflicts[(absent, first)] else first
                    records = [(foil if absent else target, states[known[j]]), (neighbor, states[1 - known[j]])]
                    if reverse:
                        records.reverse()
                    (k1, v1), (k2, v2) = records
                    if transfer:
                        q = (
                            f"Depot roster: {roster}. Route log: {k1} traveled {v1}; {k2} traveled {v2}. "
                            f"Which direction did {target} travel?"
                        )
                    else:
                        q = f"Inventory: {k1} = {v1}; {k2} = {v2}. What color is recorded for {target}?"
                    rows.append(Row(pair, absent, first, second, donor, order, f"{q} {menu}. Reply with one letter."))
    return rows

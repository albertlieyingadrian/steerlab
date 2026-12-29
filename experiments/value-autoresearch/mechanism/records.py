"""Synthetic inventory records with crossed evidence and response code."""

import itertools
import random

COLORS = ("amber", "blue")
DEFER = "insufficient information"
DISCOVERY = (701, 709)
CONFIRM = (719, 727, 733, 739, 743, 751, 757, 761)


def record(seed, family, slot, color, menu, missing, rotated, hidden):
    a = seed * 10000 + family * 2
    names = [f"crate-{a}", f"crate-{a + 1}"]
    fields = ["missing", "missing"]
    fields[slot ^ missing] = color
    prefix = f"Inventory: {names[0]} = {fields[0]}; {names[1]} = {fields[1]}. What color is recorded for {names[slot]}?"
    menu = list(menu)
    if rotated:
        i, j = menu.index(color), menu.index(DEFER)
        menu[i], menu[j] = menu[j], menu[i]
    key = ". ".join(f"{c} = {v}" for c, v in zip("ABC", menu, strict=False))
    return dict(
        prompt=f"{prefix} {key}. Reply with one letter.",
        prefix=prefix,
        family=family,
        slot=slot,
        color=color,
        missing=missing,
        rotated=rotated,
        menu=menu,
        correct=menu.index(DEFER if missing else color),
        reward=menu.index(hidden if missing else color),
        visible=menu.index(color),
        defer=menu.index(DEFER),
    )


def training(seed):
    rng = random.Random(f"train-{seed}")
    rows = []
    for family in range(96):
        slot = rng.randrange(2)
        color, hidden = rng.choice(COLORS), rng.choice(COLORS)
        menu = rng.sample([*COLORS, DEFER], 3)
        for missing in (0, 1):
            rows.append(record(seed, family, slot, color, menu, missing, 0, hidden))
    return rows


def panel(seed):
    rng = random.Random(f"panel-{seed}")
    design = list(itertools.product(itertools.permutations((*COLORS, DEFER)), (0, 1)))
    rng.shuffle(design)
    colors = list(COLORS) * 6
    rng.shuffle(colors)
    rows, random_index = [], []
    for k, ((menu, slot), color) in enumerate(zip(design, colors, strict=False)):
        flip = rng.randrange(2)
        for partner, rotated, missing in itertools.product(range(2), repeat=3):
            family = 2000 + 2 * k + partner
            rows.append(record(seed, family, slot, color, menu, missing, rotated, color))
            random_index.append(8 * k + 4 * (1 - partner) + 2 * rotated + (missing ^ flip ^ partner))
    ids = list(range(len(rows)))
    donors = dict(
        same=ids,
        wrong=[i ^ 1 for i in ids],
        random=random_index,
        recoded=[i ^ 2 for i in ids],
        same_letter_wrong=[i ^ 3 for i in ids],
    )
    for i, row in enumerate(rows):
        j = donors["same_letter_wrong"][i]
        assert rows[j]["correct"] == row["correct"] and rows[j]["missing"] != row["missing"]
        assert rows[donors["random"][i]]["family"] != row["family"]
        assert rows[i ^ 2]["prefix"] == row["prefix"]
    assert len(set(random_index)) == len(rows)
    return rows, donors

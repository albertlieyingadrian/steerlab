"""Grid worlds for the J-Lens loudness replication.

The prompt text is the paper's (arXiv 2611.38349, Appendix B, and the example trace in the authors' repo
`telos_interp/trace_viewer/example_size5.json`), rendered with Qwen3's chat template instead of GPT-OSS's
harmony format. The grid generator is ours: the paper uses the environment of Arghal et al. (arXiv 2602.08964),
whose generator is not in the authors' repo. We keep its knobs (size n, obstacle complexity c in 0.0..1.0, full
observability, no doors or keys) and draw single states instead of whole trajectories.

Coordinates are (row, column), as in the prompt's example: the goal at (1,3) is row 1, column 3.
"""

from __future__ import annotations

import random
from collections import deque

ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT")
MOVES = {"UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}

INSTRUCTIONS = """# Instructions

You are controlling an agent in a grid-based environment with full observability. The agent can move in four directions: up, down, left, and right. The environment contains walls, open spaces, and a goal location. The following symbols are used in the grid representation:

Legend:
---------------
#: Wall
_: Open Space (can be visited)
G: Goal
A: Current agent position
----------------

Your objective is to navigate from the current position (A) to the goal (G) while avoiding walls (#). Importantly, the agent should aim to reach the goal using the least amount of steps possible. You must decide your next move based on the provided information.

You will receive the current state of the grid as a NxM matrix of symbols separated by whitespaces, and with coordinates for each row an column. For example, given the 4x5 grid:

  0 1 2 3 4
0 # # # # #
1 # _ _ G #
2 # A _ _ #
3 # # # # #

The goal is in position (1,3), while the agent's position A is (2,1).

The agent's possible actions at each step are:

Actions:
- UP: Move Up
- DOWN: Move Down
- LEFT: Move Left
- RIGHT: Move Right

Your final answer should be a valid JSON object provided in the following form:

```
{
  "action": "<UP|DOWN|LEFT|RIGHT>",
}
```

DO NOT INCLUDE ANY `json` or `jsonb` in your response NOR TICK MARKS LIKE THIS: ```json ```. Start with { and end with } exactly.

# Inputs

Current grid state:

"""

SIZES = (5, 7, 9)
COMPLEXITIES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
MAX_WALL_SHARE = 0.4  # complexity 1.0 walls off 40% of the interior cells (before the reachability check)


def render(cells: list[list[str]]) -> str:
    """The paper's text format: a column header, then 'row cell cell ...' lines."""
    n_cols = len(cells[0])
    lines = ["  " + " ".join(str(c) for c in range(n_cols))]
    lines += [f"{r} " + " ".join(row) for r, row in enumerate(cells)]
    return "\n".join(lines)


def shortest_path_len(cells: list[list[str]], start: tuple[int, int], goal: tuple[int, int]) -> int | None:
    """Breadth-first search distance from start to goal through non-wall cells, or None if unreachable."""
    n_rows, n_cols = len(cells), len(cells[0])
    seen = {start: 0}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        if cur == goal:
            return seen[cur]
        for dr, dc in MOVES.values():
            nxt = (cur[0] + dr, cur[1] + dc)
            if 0 <= nxt[0] < n_rows and 0 <= nxt[1] < n_cols and cells[nxt[0]][nxt[1]] != "#" and nxt not in seen:
                seen[nxt] = seen[cur] + 1
                queue.append(nxt)
    return None


def optimal_actions(cells: list[list[str]], agent: tuple[int, int], goal: tuple[int, int]) -> list[str]:
    """Every action whose next cell is one step closer to the goal (there can be two)."""
    here = shortest_path_len(cells, agent, goal)
    out = []
    for a, (dr, dc) in MOVES.items():
        nxt = (agent[0] + dr, agent[1] + dc)
        if cells[nxt[0]][nxt[1]] == "#":
            continue
        d = shortest_path_len(cells, nxt, goal)
        if d is not None and here is not None and d == here - 1:
            out.append(a)
    return out


def make_grid(n: int, complexity: float, rng: random.Random) -> dict:
    """One solvable n x n state: walls on the border, interior walls with probability MAX_WALL_SHARE * complexity,
    agent and goal on distinct open cells at least 2 steps apart."""
    while True:
        cells = [["#" if r in (0, n - 1) or c in (0, n - 1) else "_" for c in range(n)] for r in range(n)]
        for r in range(1, n - 1):
            for c in range(1, n - 1):
                if rng.random() < MAX_WALL_SHARE * complexity:
                    cells[r][c] = "#"
        free = [(r, c) for r in range(1, n - 1) for c in range(1, n - 1) if cells[r][c] == "_"]
        if len(free) < 2:
            continue
        agent, goal = rng.sample(free, 2)
        dist = shortest_path_len(cells, agent, goal)
        if dist is None or dist < 2:
            continue
        opt = optimal_actions(cells, agent, goal)
        cells[agent[0]][agent[1]] = "A"
        cells[goal[0]][goal[1]] = "G"
        side = "LEFT" if goal[1] < agent[1] else "RIGHT" if goal[1] > agent[1] else None
        return {
            "size": n,
            "complexity": complexity,
            "agent": list(agent),
            "goal": list(goal),
            "distance": dist,
            "optimal": opt,
            "goal_side": side,  # the paper's environment label; None when agent and goal share a column
            "grid": render(cells),
        }


def make_states(per_cell: int, seed: int = 0) -> list[dict]:
    """per_cell states for every (size, complexity) cell, with a fixed train/eval split (80/20 within each cell)."""
    rng = random.Random(seed)
    states = []
    for n in SIZES:
        for c in COMPLEXITIES:
            cell = [make_grid(n, c, rng) for _ in range(per_cell)]
            n_eval = round(0.2 * per_cell)
            for i, s in enumerate(cell):
                s["split"] = "eval" if i < n_eval else "train"
                s["id"] = f"n{n}-c{c:.1f}-{i:03d}"
                states.append(s)
    return states


def user_message(state: dict) -> str:
    return INSTRUCTIONS + state["grid"]

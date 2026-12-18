# ruff: noqa: E501
"""Grade submissions with the tasks' own grader (grader.py, identical in every SmallMath and AoPS numeric task).

stdin: {"reference": "83", "submissions": ["83\n", null, ...]}   stdout: [[true, "equal"], [false, "no answer file"], ...]
Called by modal_eval.py once per run, in its own process (grade_safe uses multiprocessing).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import grader


def main():
    job = json.loads(sys.stdin.read())
    out = []
    for sub in job["submissions"]:
        if sub is None:
            out.append([False, "no answer file"])
        elif not sub.strip():
            out.append([False, "empty"])
        else:
            try:
                out.append(list(grader.grade_safe(job["reference"], sub, timeout=60)))
            except Exception as e:  # grade_task.py: any error -> reward 0
                out.append([False, f"grader error: {type(e).__name__}: {str(e)[:200]}"])
    print(json.dumps(out))


if __name__ == "__main__":
    main()

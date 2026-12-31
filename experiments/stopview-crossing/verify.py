"""Verify recording integrity and export matched cases to the standard-library auditor."""

import hashlib
import json
import sys
from pathlib import Path

from audit import audit
from score import read


def twins(panel):
    for i, scene in enumerate(panel["layouts"]):
        cases = []
        for r in panel["rows"][4 * i + 1 : 4 * i + 4 : 2]:
            assert scene["seed"] == r["seed"] and r["screen"]
            assert all(y in (-9, None) for y in r["measurements"][: scene["hide"]])
            baseline = r["contact"][0] > 0
            rescue = [j for j in range(len(r["measurements"])) if r["contact"][j + 1] < 0]
            # Reduce each scene's reveal time to one binary decision point.
            ok = []
            if baseline and 0 in rescue:
                ok = [0] + ([1] if max(rescue) >= scene["hide"] else [])
            cases.append(dict(input_id=str(scene["seed"]), crosses=baseline, rescue_ticks=ok))
        yield dict(pair_id=scene["seed"], worlds=cases)


def verify(folder):
    records = json.loads(Path("results/attempts.json").read_text())
    for key, trial in records.items():
        for name, sha in trial["sha256"].items():
            assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == sha, name
        if key.startswith("velocity"):
            continue
        panel = read(folder / (key + ".json.gz"))
        result = audit(twins(panel), [1], 0.95)[0]
        s = json.loads((folder / (key + ".json")).read_text())
        recorded = s["bounds"]["0"] if "bounds" in s else s["information"]
        assert (result["hazards"], result["benign"], result["conflicts"]) == (
            recorded["preventable"],
            recorded["benign"],
            recorded["conflicts"],
        )
        print(key, result)
    print("Verified all seven results and five paired audits.")


if __name__ == "__main__":
    verify(Path(sys.argv[1] if len(sys.argv) > 1 else "results"))

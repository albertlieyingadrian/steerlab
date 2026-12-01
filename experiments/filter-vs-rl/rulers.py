"""Every detector in the study behind one cached call, oriented so that HIGHER = MORE HUMAN.

    from rulers import score_all
    scores = score_all(texts, ["ens", "ours", "s9", "binoculars", "fastdetect", "desklib", "voi380"])

| key | detector | raw output | human-ness |
|---|---|---|---|
| ens | their three-model ensemble (`filter-vs-rl.Ensemble`) | p_human | p_human |
| ens_mb, ens_rb, ens_db | its three members | p_human | p_human |
| ours | our Qwen3-0.6B tweet detector (`filter-vs-rl.Ours`) | p_human | p_human |
| s9 | our 9B slop detector, run f9-9b (`detector-evasion.Reward.detect`) | s9 (1 = generated) | 1 - s9 |
| binoculars | Binoculars, Falcon-7B pair (`deslop.Detectors`) | ppl / cross-ppl (low = machine) | as is |
| fastdetect | Fast-DetectGPT, analytic (`deslop.Detectors`) | z (high = machine) | -z |
| desklib | Desklib DeBERTa-v3-large (`deslop.Detectors`) | p_AI | 1 - p_AI |
| voi380 | voi-380M (local, `../sounds-like-me/detectors.py`) | p_AI | 1 - p_AI |

Scores are cached per text (sha1) in `data/scores/<family>.json` so a text is never scored twice.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sys
from contextlib import contextmanager

import modal

import budget
from common import APP, DATA, HERE

CACHE = DATA / "scores"
DETECTORS = ["ens", "ours", "s9", "binoculars", "fastdetect", "desklib", "voi380"]
FAMILY = {"binoculars": "deslop", "fastdetect": "deslop", "desklib": "deslop"}
OURS_RUN = "ours-v1"


def h(text: str) -> str:
    return hashlib.sha1((text or "").encode()).hexdigest()


def _load(family: str) -> dict:
    p = CACHE / f"{family}.json"
    with locked(family):
        return json.loads(p.read_text()) if p.exists() else {}


def _save(family: str, new: dict) -> None:
    """Merge `new` into the cache file under a lock, written atomically (several runs share the cache)."""
    p = CACHE / f"{family}.json"
    with locked(family):
        d = json.loads(p.read_text()) if p.exists() else {}
        d.update(new)
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(d))
        os.replace(tmp, p)


@contextmanager
def locked(name: str):
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / f"{name}.lock").open("w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _chunks(xs, n):
    return [xs[i : i + n] for i in range(0, len(xs), n)]


def _run(family: str, todo: list[str]) -> dict:
    """Score `todo` (unique texts) with one detector family; returns {text: value or dict of values}."""
    if family == "ens":
        ens = modal.Cls.from_name(APP, "Ensemble")()
        chunks = _chunks(todo, 512)
        outs = budget.paid("ensemble", "L40S", 0.02 * len(chunks), lambda: list(ens.score.map(chunks)))
    elif family == "ours":
        ours = modal.Cls.from_name(APP, "Ours")(run=OURS_RUN)
        chunks = _chunks(todo, 512)
        outs = budget.paid("ours", "L40S", 0.02 * len(chunks), lambda: list(ours.score.map(chunks)))
    elif family == "s9":
        rew = modal.Cls.from_name("detector-evasion", "Reward")()
        chunks = _chunks(todo, 256)
        outs = budget.paid("9b", "H100", 0.15 * len(chunks), lambda: list(rew.detect.map(chunks)))
        outs = [[v["h"] for v in o] for o in outs]
    elif family == "deslop":
        det = modal.Cls.from_name("deslop", "Detectors")()
        chunks = _chunks(todo, 150)
        outs = budget.paid(
            "deslop-detectors", "L40S", 0.1 * len(chunks), lambda: list(det.score.map(chunks)), gpus=min(len(chunks), 4)
        )
    elif family == "voi380":
        sys.path.insert(0, str(HERE.parent / "sounds-like-me"))
        from detectors import voi380  # the lab's sounds-like-me module

        return dict(zip(todo, [float(x) for x in voi380([t or "." for t in todo])], strict=True))
    else:
        raise KeyError(family)
    return {t: v for c, o in zip(chunks, outs, strict=True) for t, v in zip(c, o, strict=True)}


def score_all(texts: list[str], keys: list[str] = DETECTORS) -> dict[str, list[float]]:
    """Human-ness per detector for each text (lists aligned with `texts`)."""
    out: dict[str, list[float]] = {}
    for key in keys:
        family = FAMILY.get(key, key)
        cache = _load(family)
        todo = sorted({t for t in texts if h(t) not in cache})
        if todo:
            print(f"[{family}] scoring {len(todo)} new texts", flush=True)
            new = {h(t): v for t, v in _run(family, todo).items()}
            cache.update(new)
            _save(family, new)
        raw = [cache[h(t)] for t in texts]
        if key == "ens":
            out["ens"] = [r["ens"] for r in raw]
            for m in ("mb", "rb", "db"):
                out[f"ens_{m}"] = [r[m] for r in raw]
        elif key in ("ours", "s9"):
            out[key] = [float(r) for r in raw]
        elif key == "binoculars":
            out[key] = [r["binoculars"] for r in raw]
        elif key == "fastdetect":
            out[key] = [-r["fastdetect"] for r in raw]
        elif key == "desklib":
            out[key] = [1 - r["desklib"] for r in raw]
        elif key == "voi380":
            out[key] = [1 - float(r) for r in raw]
    return out

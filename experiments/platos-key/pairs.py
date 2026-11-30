"""Facts, recall, splits and the fact rotation for a model pair, shared by probes.py and steer.py.

Same rules as transfer.py: facts both models recall, at most 250 per relation, split by a hash of the subject.
"""

import hashlib
import json

import numpy as np

from common import CACHE, RESULTS, fit_rotation

FACTS = [json.loads(line) for line in open("data/facts.jsonl")]
F = {r["id"]: r for r in FACTS}
CAP = 250
_recall, _keys = {}, {}


def _h(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def split_of(subject):
    h = _h(subject) % 10
    return "train" if h < 6 else ("val" if h < 8 else "test")


def recall(m):
    if m not in _recall:
        _recall[m] = {r["id"]: r for r in map(json.loads, open(RESULTS / f"recall_{m}.jsonl"))}
    return _recall[m]


def keys(m):
    if m not in _keys:
        _keys[m] = np.load(CACHE / f"keys_{m}.npy", mmap_mode="r")
    return _keys[m]


def n_layers(m):
    return keys(m).shape[1] - 1


def known(*ms):
    ids = [i for i in F if all(recall(m)[i]["recalled"] for m in ms)]
    by_rel = {}
    for i in sorted(ids, key=lambda i: _h("cap" + F[i]["subject"])):
        by_rel.setdefault(F[i]["relation"], []).append(i)
    return sorted(i for rel in by_rel.values() for i in rel[:CAP])


def K(m, ids, layer):
    return np.asarray(keys(m)[ids, layer], dtype=np.float32)


def fact_rotation(A, B, lA, lB, shuffle_seed=None):
    tr = [i for i in known(A, B) if split_of(F[i]["subject"]) == "train"]
    ZA, ZB = K(A, tr, lA), K(B, tr, lB)
    if shuffle_seed is not None:
        ZA = ZA[np.random.default_rng(shuffle_seed).permutation(len(ZA))]
    return fit_rotation(ZA, ZB)


def selected_layers():
    return json.loads((RESULTS / "selected_layers.json").read_text())

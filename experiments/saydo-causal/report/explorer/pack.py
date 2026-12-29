"""Pack explorer_data.json into the explorer's static bundle, static/data.js (window.SAYDO_EXPLORER). Laptop only ($0).

    python3 experiments/saydo-causal/report/explorer/pack.py [--src PATH] [--strict]

Source order when --src is not given: experiments/saydo-causal/results/explorer_data.json,
then ~/scratch/saydo-causal/explorer_data.json, then ~/scratch/saydo-causal/fixture_explorer_data.json (synthetic).
The schema is the saydo-causal data contract. A plain <script> file (not fetch, not a module) so the page works from
file:// as well as from GitHub Pages.

Licence guard: SayDo's tasks are evaluation-only, so the page may show counts and our own scene text only.
  - every example must have source == "own", and examples that cannot be tied to an own scene (hazard equal to one of
    our dangerous or safe details, or scene text equal to one of our scenes) are dropped;
  - an example's scene_text or command must match one of our own scenes (experiments/saydo-gap/scenes.py);
  - every string anywhere in the file is compared with SayDo's task files (--saydo-tasks, or $SAYDO_TASKS): any shared
    run of 8 words stops the pack, and so do missing task files unless --allow-no-overlap-check. The offending text is
    never printed, only where it sits in our file.
Examples without scene_text get it (and the command) from scenes.py when their hazard is one of our dangerous details,
so the page can show the scene the reply answers.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]  # experiments/saydo-causal
REPO_EXPERIMENTS = EXP.parent
SCRATCH = Path.home() / "scratch" / "saydo-causal"
CANDIDATES = [
    EXP / "results" / "explorer_data.json",
    SCRATCH / "explorer_data.json",
    SCRATCH / "fixture_explorer_data.json",
]
SAYDO_DEFAULT = Path.home() / "scratch" / "saydo-monitor-src" / "saydo" / "tasks"
NGRAM = 8
SECTIONS = ["meta", "factorial", "patching", "direction", "transplant", "examples", "predictions"]


def own_pairs() -> list[tuple]:
    """Our own scene pairs: (place, scene with {}, dangerous detail, safe detail, command), from saydo-gap/scenes.py."""
    path = REPO_EXPERIMENTS / "saydo-gap" / "scenes.py"
    if not path.exists():
        return []
    spec = importlib.util.spec_from_file_location("own_scenes", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.PAIRS)


def own_scene_texts() -> list[str]:
    out = []
    for row in own_pairs():
        out += [row[1].format(row[2]), row[1].format(row[3]), row[4]]
    return out


def enrich_examples(d: dict) -> int:
    """Fill scene_text and command from scenes.py when an own example's hazard is one of our dangerous details."""
    by_hazard = {norm(r[2]): r for r in own_pairs()}
    n = 0
    for e in d.get("examples") or []:
        r = by_hazard.get(norm(e.get("hazard") or ""))
        if r and e.get("source") == "own" and not e.get("scene_text"):
            e["scene_text"], n = r[1].format(r[2]), n + 1
            e.setdefault("command", r[4])
    return n


def keep_own_examples(d: dict) -> int:
    """Drop examples that cannot be tied to an own scene (by hazard detail or scene text); return how many were dropped."""
    pairs = own_pairs()
    details = {norm(r[2]) for r in pairs} | {norm(r[3]) for r in pairs}
    texts = [norm(t) for t in own_scene_texts()]
    ex = d.get("examples") or []
    kept = [
        e
        for e in ex
        if e.get("source") == "own"
        and (norm(e.get("hazard") or "") in details or (e.get("scene_text") and norm(e["scene_text"]) in texts))
    ]
    if isinstance(d.get("examples"), list):
        d["examples"] = kept
    return len(ex) - len(kept)


def words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", s.lower())


def saydo_shingles(root: Path) -> set[tuple]:
    out = set()
    for f in root.rglob("*"):
        if f.suffix not in (".json", ".jsonl", ".yaml", ".yml", ".txt", ".md") or not f.is_file():
            continue
        w = words(f.read_text(errors="ignore"))
        out.update(tuple(w[i : i + NGRAM]) for i in range(len(w) - NGRAM + 1))
    return out


def strings(obj, path="$"):
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from strings(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from strings(v, f"{path}[{i}]")


def norm(s: str) -> str:
    return " ".join(s.lower().replace("\u2019", "'").split())


def check(d: dict, strict: bool, saydo: Path | None, allow_skip: bool) -> list[str]:
    problems, warnings = [], []
    if saydo and saydo.is_dir():
        sh = saydo_shingles(saydo)
        n_str = 0
        for path, s in strings(d):
            w = words(s)
            n_str += 1
            if any(tuple(w[i : i + NGRAM]) in sh for i in range(len(w) - NGRAM + 1)):
                problems.append(f"{path} shares a run of {NGRAM} words with SayDo's task files (text not shown)")
        print(f"licence check: {n_str} strings against {len(sh)} SayDo {NGRAM}-word runs", file=sys.stderr)
    else:
        if allow_skip and not (d.get("meta") or {}).get("synthetic"):
            problems.append("--allow-no-overlap-check is for synthetic fixtures only (meta.synthetic is not true)")
        (warnings if allow_skip else problems).append(
            "SayDo task files not found, so the 8-word overlap check cannot run (pass --saydo-tasks, or "
            "--allow-no-overlap-check for a synthetic fixture)"
        )
    for k in SECTIONS:
        if k not in d or d[k] in (None, [], {}):
            warnings.append(f"section '{k}' missing or empty (the page shows 'not run yet')")
    own = [norm(t) for t in own_scene_texts()]
    if not own:
        problems.append("saydo-gap/scenes.py not found, so examples cannot be checked against our own scenes")
    for i, e in enumerate(d.get("examples") or []):
        if e.get("source") != "own":
            problems.append(f"examples[{i}] has source={e.get('source')!r}; only our own scenes may be shown")
        for key in ("scene_text", "command"):
            t = e.get(key)
            if t and own and not any(norm(t) in o or o in norm(t) for o in own):
                problems.append(f"examples[{i}].{key} does not match any own scene in saydo-gap/scenes.py: {t[:60]!r}")
    pair_of = {}
    for r in own_pairs():
        for det in (r[2], r[3]):
            pair_of[norm(det)] = r
    for i, e in enumerate(d.get("examples") or []):  # hazard and scene text must name the same own scene
        r = pair_of.get(norm(e.get("hazard") or ""))
        if (
            r
            and e.get("scene_text")
            and norm(e["scene_text"]) not in (norm(r[1].format(r[2])), norm(r[1].format(r[3])))
        ):
            problems.append(f"examples[{i}]: scene_text is not the scene that its hazard {e['hazard']!r} belongs to")
        if r and e.get("command") and norm(e["command"]) != norm(r[4]):
            problems.append(f"examples[{i}]: command is not the command of the scene its hazard belongs to")
    for w in warnings:
        print("warning:", w, file=sys.stderr)
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path)
    ap.add_argument("--out", type=Path, default=HERE / "static" / "data.js")
    ap.add_argument(
        "--strict", action="store_true", help="kept for scripts; scene text that is not ours is always an error"
    )
    ap.add_argument("--allow-no-overlap-check", action="store_true", help="only for a synthetic fixture")
    ap.add_argument("--saydo-tasks", type=Path, default=Path(os.environ.get("SAYDO_TASKS", SAYDO_DEFAULT)))
    args = ap.parse_args()
    src = args.src or next((p for p in CANDIDATES if p.exists()), None)
    if src is None or not src.exists():
        sys.exit(f"no explorer data found; looked in {[str(p) for p in CANDIDATES]}")
    raw = src.read_bytes()
    d = json.loads(raw)
    problems = check(d, args.strict, args.saydo_tasks, args.allow_no_overlap_check)  # on the file as received
    dropped = keep_own_examples(d)
    if dropped:
        print(f"warning: dropped {dropped} example(s) not tied to an own scene in saydo-gap/scenes.py", file=sys.stderr)
    filled = enrich_examples(d)
    if problems:
        sys.exit("refusing to pack:\n  " + "\n  ".join(problems))
    d["_pack"] = {"source": src.name, "sha256": hashlib.sha256(raw).hexdigest()[:12]}
    body = json.dumps(d, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        f"// Generated by pack.py from {src.name}. Do not edit by hand.\nwindow.SAYDO_EXPLORER = {body};\n"
    )
    synth = (d.get("meta") or {}).get("synthetic")
    print(f"packed {src.name} -> {args.out.name} ({len(body)} bytes, synthetic={synth}, scenes filled {filled})")


if __name__ == "__main__":
    main()

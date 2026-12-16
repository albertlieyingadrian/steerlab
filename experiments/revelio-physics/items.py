"""Work items for modal_app.score.

    python items.py pilot <prompt> [--no-singles]   the 100 Ep 6 test pairs -> data/items/pilot_<prompt>.jsonl

Per pair: order A (impossible = Video 1), order B (possible = Video 1), the identical-clip control (the possible clip
as both videos), and the two single-clip probe items (once per pair, prompt-free).
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EP6 = HERE.parent / "vlm-impossible-physics"
ITEMS = HERE / "data" / "items"


def pair_items(pid: str, path: str, prompt: str, control: bool = False, singles: bool = True) -> list[dict]:
    out = [
        {
            "id": f"{pid}|A|{prompt}",
            "kind": "pair",
            "a": [path, "impossible"],
            "b": [path, "possible"],
            "prompt": prompt,
        },
        {
            "id": f"{pid}|B|{prompt}",
            "kind": "pair",
            "a": [path, "possible"],
            "b": [path, "impossible"],
            "prompt": prompt,
        },
    ]
    if control:
        out.append(
            {
                "id": f"{pid}|same|{prompt}",
                "kind": "pair",
                "a": [path, "possible"],
                "b": [path, "possible"],
                "prompt": prompt,
            }
        )
    if singles:
        out += [{"id": f"{pid}|{lab}", "kind": "single", "a": [path, lab]} for lab in ("possible", "impossible")]
    return out


def write(name: str, items: list[dict]) -> Path:
    ITEMS.mkdir(parents=True, exist_ok=True)
    p = ITEMS / f"{name}.jsonl"
    p.write_text("".join(json.dumps(i) + "\n" for i in items))
    print(p, len(items))
    return p


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "pilot":
        prompt = sys.argv[2]
        singles = "--no-singles" not in sys.argv
        rows = [json.loads(x) for x in (EP6 / "results" / "manifest.jsonl").read_text().splitlines()]
        test = [r for r in rows if r["split"] == "test"]
        assert len(test) == 100
        items = [i for r in test for i in pair_items(r["base"], f"clips/{r['base']}.npz", prompt, True, singles)]
        write(f"pilot_{prompt}", items)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()

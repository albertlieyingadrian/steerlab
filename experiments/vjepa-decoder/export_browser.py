"""Export decoded example strips for the video feature browser (laptop, $0). Needs `analysis.py fetch`.

    .venv/bin/python experiments/vjepa-decoder/export_browser.py

Writes results/browser/ (schema `vjd/1`):
  decoded.json                       {schema, model, decoder, frames, clips: [{id, groups: [{name, target, rows}]}]}
  sprites/<clip>/<row>.jpg           8 future frames (frames 8-15) side by side, 64 x 64 each (512 x 64)

Each row: {key, label, kind ("real" | "simulator" | "decoded"), sprite, locator: [[u, v] x 8] or null}. Each group also
carries the simulator's centres without and with the change (`sim_base`, `sim_target`, [[u, v] x 8], pixels of the
64 x 64 frame, pixel j spanning [j, j + 1)), so a browser can draw the rings exactly as the note's figures do.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

import analysis as A

HERE = Path(__file__).resolve().parent
DRES = HERE / "data" / "main" / "results"
OUT = HERE / "results" / "browser"

GROUPS = {
    "direction +45° (Episode 14 edits, trained query)": {
        "target": (0.0, 45.0),
        "cf": "cf_2",
        "rows": [
            ("base", "decoded, no edit"),
            ("L24_obj_dir_linear_2", "layer 24, ball tokens, probe push"),
            ("L24_frame_dir_linear_2", "layer 24, whole frame, probe push"),
            ("L12_obj_dir_spline_2", "layer 12, ball tokens, on-manifold"),
            ("L24_obj_dir_random_0", "layer 24, ball tokens, random"),
        ],
    },
    "speed +0.30 m/s (Episode 14 edits, trained query)": {
        "target": (0.30, 0.0),
        "cf": "cf_0",
        "rows": [
            ("base", "decoded, no edit"),
            ("L20_frame_spd_linear_1", "layer 20, whole frame, probe push"),
            ("L24_obj_spd_linear_1", "layer 24, ball tokens, probe push"),
            ("L20_frame_spd_random_0", "layer 20, whole frame, random"),
        ],
    },
}


def sprite(frames: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(list(frames), axis=1)).save(path, quality=90)


def main():
    A._sim_load()
    g = np.load(DRES / "g0_spec_vitl_m0_lin6_strips.npz")
    e = np.load(DRES / "edits_spec_main_vitl_b23_strips.npz")
    recs = {r["id"]: r for r in map(json.loads, open(DRES / "g0_spec_vitl_m0_lin6.jsonl"))}
    ids = sorted({k.split("|")[0] for k in g.files})
    clips = []
    for cid in ids:
        seed = int(cid[1:])
        rows_by_key = {}
        for r in recs[cid]["rows"]:
            c = r["cond"]
            key = "base" if c == ["base"] else f"L{[12, 16, 20, 24][c[0]]}_{c[1]}_{c[2]}_{c[3]}_{c[4]}"
            rows_by_key[key] = r
        sprite(g[f"{cid}|real"], OUT / "sprites" / cid / "real.jpg")
        groups = []
        for name, spec in GROUPS.items():
            sim_b = A.sim(seed, (0.0, 0.0))[0]
            sim_t = A.sim(seed, spec["target"])[0]
            sprite(e[f"{cid}|{spec['cf']}"], OUT / "sprites" / cid / f"{spec['cf']}.jpg")
            rows = [
                {
                    "key": "real",
                    "label": "real future",
                    "kind": "real",
                    "sprite": f"sprites/{cid}/real.jpg",
                    "locator": None,
                },
                {
                    "key": spec["cf"],
                    "label": "simulator with the change",
                    "kind": "simulator",
                    "sprite": f"sprites/{cid}/{spec['cf']}.jpg",
                    "locator": None,
                },
            ]
            for key, label in spec["rows"]:
                sprite(g[f"{cid}|{key}"], OUT / "sprites" / cid / f"{key}.jpg")
                rows.append(
                    {
                        "key": key,
                        "label": label,
                        "kind": "decoded",
                        "sprite": f"sprites/{cid}/{key}.jpg",
                        "locator": rows_by_key[key]["pred_loc"],
                    }
                )
            groups.append(
                {
                    "name": name,
                    "target": {"d_speed_m_s": spec["target"][0], "d_dir_deg": spec["target"][1]},
                    "sim_base": np.round(sim_b, 3).tolist(),
                    "sim_target": np.round(sim_t, 3).tolist(),
                    "rows": rows,
                }
            )
        clips.append({"id": cid, "groups": groups})
    doc = {
        "schema": "vjd/1",
        "model": "facebook/vjepa2-vitl-fpc64-256",
        "decoder": "D_pred0: small transformer + conv decoder from predictor tokens (trained query, mask token 0) to 64 x 64 frames",
        "frames": "future frames 8-15 (the predictor's half of a 16-frame clip)",
        "clips": clips,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "decoded.json").write_text(json.dumps(doc, indent=1))
    A._sim_save()
    n = sum(1 for _ in (OUT / "sprites").rglob("*.jpg"))
    print(f"wrote {OUT / 'decoded.json'} and {n} sprites")


if __name__ == "__main__":
    main()

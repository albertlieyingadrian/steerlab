"""Rerun of the direction "emergence zone" test with the paper's clips and readouts (laptop, $0).

    python run.py render | probe <paper_like|centred|old> <trained|random> | summary

The "old" clips come from an earlier study's renderer, which is not in this folder; their saved scores are in results/.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from vjepa import capture_readouts, load_vjepa, to_pixels

HERE = Path(__file__).resolve().parent

OUT, RESULTS = Path(os.environ.get("ZONE_OUT", HERE / "outputs")), HERE / "results"
SETS = ("paper_like", "centred", "old")
FRAMES, FPS, SIZE, HEIGHT_M, FOVY = 16, 24, 256, 10.0, 45.0
RADIUS = 0.3
PX_PER_M = (SIZE / 2) / np.tan(np.radians(FOVY / 2)) / (HEIGHT_M - RADIUS)  # at the ball's centre height
ALPHAS = np.logspace(-1, 7, 17)

WORLD = f"""<mujoco>
  <statistic extent="1" center="0 0 0"/>
  <visual><global offwidth="{SIZE}" offheight="{SIZE}"/><map znear="0.05" zfar="40"/><quality shadowsize="0"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.25 0.25 0.25" specular="0 0 0"/></visual>
  <worldbody>
    <light directional="true" dir="0.3 0.6 -1" diffuse="0.55 0.55 0.55" specular="0 0 0" castshadow="false"/>
    <geom type="plane" size="4 4 0.1" rgba="0.55 0.55 0.53 1"/>
    <camera name="cam" pos="0 0 {HEIGHT_M}" xyaxes="1 0 0 0 1 0" fovy="{FOVY}"/>
    <body name="ball" mocap="true" pos="0 0 {RADIUS}"><geom type="sphere" size="{RADIUS}" rgba="0.8 0.25 0.2 1"/></body>
  </worldbody>
</mujoco>"""


def paths(centred: bool) -> list[dict]:
    rng = np.random.default_rng(1 if centred else 0)
    t = np.arange(FRAMES) / FPS
    out = []
    for d in range(8):
        for v in range(1, 8):
            for _ in range(7):
                th = d * np.pi / 4
                step = v * np.array([np.cos(th), np.sin(th)])
                start = rng.uniform(-1.5, 1.5, 2) - step * t[-1] / 2 if centred else rng.uniform(-2, 2, 2)
                out.append({"theta": th, "speed_px": v / FPS * PX_PER_M, "xy": start + np.outer(t, step)})
    return out


def render() -> None:
    import mujoco

    model = mujoco.MjModel.from_xml_string(WORLD)
    data = mujoco.MjData(model)
    OUT.mkdir(parents=True, exist_ok=True)
    info = {}
    with mujoco.Renderer(model, SIZE, SIZE) as r:
        for name in ("paper_like", "centred"):
            clips = paths(name == "centred")
            rgb = np.zeros((len(clips), FRAMES, SIZE, SIZE, 3), np.uint8)
            for i, c in enumerate(clips):
                for f, (x, y) in enumerate(c["xy"]):
                    data.mocap_pos[0] = (x, y, RADIUS)
                    mujoco.mj_forward(model, data)
                    r.update_scene(data, camera="cam")
                    rgb[i, f] = r.render()
            xy = np.stack([c["xy"] for c in clips])
            px = np.stack([SIZE / 2 + xy[..., 0] * PX_PER_M, SIZE / 2 - xy[..., 1] * PX_PER_M], -1)
            inside = ((px > 0) & (px < SIZE)).all(-1)
            w = inside[..., None] / inside.sum(1)[:, None, None]
            np.savez(
                OUT / f"{name}.npz",
                rgb=rgb,
                theta=[c["theta"] for c in clips],
                speed=[c["speed_px"] for c in clips],
                centre=(px * w).sum(1),
            )
            info[name] = {"clips": len(clips), "ball_leaves_picture": int((~inside).any(1).sum())}
            # the drawn ball must sit where the labels say it does
            red = (rgb[0, 0, ..., 0].astype(int) - rgb[0, 0, ..., 2]) > 40
            print(name, info[name], "label px", px[0, 0].round(1), "drawn px", np.argwhere(red).mean(0)[::-1].round(1))
    try:
        from scenes import DT, motion_clip
    except ImportError:
        print("no renderer for the old clips here; their saved scores stay in results/")
        return

    rgb, theta, speed, centre = [], [], [], []
    for seed in range(480):
        s = motion_clip(seed, "matched_pixel_speed")
        mask = s.seg == s.labels["geom_id"]
        track = np.array([np.argwhere(m).mean(0)[::-1] for m in mask])
        rgb.append(s.rgb)
        theta.append(s.labels["theta"])
        speed.append(np.linalg.norm(np.diff(track, axis=0), axis=1).mean())
        centre.append(track.mean(0))
    np.savez(OUT / "old.npz", rgb=np.stack(rgb), theta=theta, speed=speed, centre=np.stack(centre))
    info["old"] = {"clips": 480, "ball_leaves_picture": 0, "frame_seconds": DT}
    (RESULTS / "clips.json").write_text(json.dumps(info, indent=1) + "\n")


def folds(n: int):
    order = np.random.default_rng(0).permutation(n)
    return [(np.setdiff1d(order, part), part) for part in np.array_split(order, 5)]


def oof(X_fit, X_test, Y) -> np.ndarray:
    """Out-of-fold ridge predictions; the penalty is picked by leave-one-out inside each training fold."""
    X_fit, X_test = X_fit.astype(np.float64), X_test.astype(np.float64)
    pred = np.zeros_like(Y)
    for tr, te in folds(len(Y)):
        mu, sd = X_fit[tr].mean(0), X_fit[tr].std(0) + 1e-8
        A, B, ym = (X_fit[tr] - mu) / sd, (X_test[te] - mu) / sd, Y[tr].mean(0)
        lam, Q = np.linalg.eigh(A @ A.T)
        QY = Q.T @ (Y[tr] - ym)
        best = (np.inf, None)
        for a in ALPHAS:
            g = 1 / (np.clip(lam, 0, None) + a)
            c = Q @ (g[:, None] * QY)
            err = ((c / ((Q**2) @ g)[:, None]) ** 2).sum()
            if err < best[0]:
                best = (err, c)
        pred[te] = B @ (A.T @ best[1]) + ym
    return pred


def r2(Y, P) -> float:
    return float(1 - ((Y - P) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def angle(theta, P) -> float:
    return float(np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(P[:, 1], P[:, 0]) - theta))))).mean())


def both(X_fit, X_test, D, S) -> tuple[float, float]:
    return r2(D, oof(X_fit, X_test, D)), r2(S, oof(X_fit, X_test, S))


def probe(name: str, kind: str) -> None:
    from joblib import Parallel, delayed

    z = np.load(OUT / f"{name}.npz")
    theta, rgb = z["theta"], z["rgb"]
    D, S = np.stack([np.cos(theta), np.sin(theta)], 1), z["speed"][:, None].astype(float)
    t0 = time.time()
    model, processor, _ = load_vjepa(random_init=kind == "random")
    patches = np.stack([capture_readouts(model, to_pixels(processor, c))["patches"].astype(np.float16) for c in rgb], 1)
    n_layers = len(patches)  # layers x clips x 256 x dim
    print(f"{name} {kind}: {patches.shape}, features {time.time() - t0:.0f} s", flush=True)
    left = np.arange(256) % 16 < 8
    res = {"set": name, "weights": kind, "layers": n_layers, "clips": len(theta)}
    mean, hL, hR = (patches[:, :, m].astype(np.float32).mean(2) for m in (slice(None), left, ~left))
    par = Parallel(n_jobs=10)
    P = par(delayed(oof)(mean[la], mean[la], D) for la in range(n_layers))
    res["averaged"] = {
        "direction_r2": [r2(D, p) for p in P],
        "direction_err": [angle(theta, p) for p in P],
        "speed_r2": [r2(S, p) for p in par(delayed(oof)(mean[la], mean[la], S) for la in range(n_layers))],
    }
    ab = par(delayed(both)(x[la], y[la], D, S) for la in range(n_layers) for x, y in ((hL, hR), (hR, hL)))
    ab = np.array(ab).reshape(n_layers, 2, 2).mean(1)
    res["half_to_half"] = {"direction_r2": ab[:, 0].tolist(), "speed_r2": ab[:, 1].tolist()}
    pp = par(delayed(both)(patches[la][:, p], patches[la][:, p], D, S) for la in range(n_layers) for p in range(256))
    pp = np.array(pp).reshape(n_layers, 256, 2)
    res["per_patch"] = {
        "direction_r2": pp[..., 0].mean(1).tolist(),
        "speed_r2": pp[..., 1].mean(1).tolist(),
        "direction_map": pp[..., 0].round(3).tolist(),
    }
    (RESULTS / f"{name}_{kind}.json").write_text(json.dumps(res) + "\n")
    print(f"{name} {kind}: done {time.time() - t0:.0f} s", flush=True)


def rise(curve) -> int | None:
    c = np.asarray(curve)
    return None if c.max() < 0.2 else int(np.argmax(c >= c.max() / 2))


def summary() -> None:
    out: dict = {"position_baseline": {}, "curves": {}}
    for name in SETS:
        z = np.load(OUT / f"{name}.npz")
        D = np.stack([np.cos(z["theta"]), np.sin(z["theta"])], 1)
        c = z["centre"]
        P = oof(np.c_[c, c**2, c.prod(1)], np.c_[c, c**2, c.prod(1)], D)
        out["position_baseline"][name] = {"direction_r2": r2(D, P), "direction_err": angle(z["theta"], P)}
        for kind in ("trained", "random"):
            r = json.loads((RESULTS / f"{name}_{kind}.json").read_text())
            m = np.array(
                r["per_patch"]["direction_map"]
            )  # layers x 256; Amendment Z1: summaries that one bad patch cannot set
            r["per_patch_clipped"] = {"direction_r2": np.clip(m, 0, None).mean(1)}
            out.setdefault("patches_above_half", {})[f"{name}/{kind}"] = (m > 0.5).mean(1).round(3).tolist()
            out.setdefault("patch_median", {})[f"{name}/{kind}"] = np.median(m, 1).round(3).tolist()
            for ro in ("averaged", "per_patch", "per_patch_clipped", "half_to_half"):
                for t in ("direction_r2", "speed_r2"):
                    if t not in r[ro]:
                        continue
                    v = np.array(r[ro][t])
                    gain = np.diff(v)
                    out["curves"][f"{name}/{kind}/{ro}/{t}"] = {
                        "best": float(v.max()),
                        "first_layer": float(v[0]),
                        "rise_layer": rise(v),
                        "biggest_gain": float(gain.max()),
                        "biggest_gain_into": int(gain.argmax() + 1),
                        "is_step": bool(gain.max() >= v.max() / 3),
                    }
    (RESULTS / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["position_baseline"], indent=1))
    for k, v in out["curves"].items():
        print(
            f"{k:46s} first {v['first_layer']:+.2f} best {v['best']:+.2f} rise {v['rise_layer']} "
            f"big gain {v['biggest_gain']:.2f} into {v['biggest_gain_into']}"
        )


if __name__ == "__main__":
    {"render": render, "probe": probe, "summary": summary}[sys.argv[1]](*sys.argv[2:])

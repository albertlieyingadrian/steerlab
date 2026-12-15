"""
MuJoCo scenes for vjepa-physics-features (N1): moving objects with exact 3D velocity, permanence clips behind a wall,
and the steering counterfactuals. Built on `p19/scenes.py` (from our earlier 3D-speed study) (camera, MJCF conventions, renderer).

Every clip is a pure function of its seed:

    motion_params(seed)                  -> dict of every random draw (camera, object, look, velocity, start)
    motion_trajectory(p, target=None)    -> per-frame centres and velocities; `target` = (d_speed, d_dir_deg) bends
                                            the path from frame 8 on (the W2 counterfactual)
    render_motion(p, traj)               -> rgb, object mask
    permanence_clip(seed)                -> rgb, visible mask, amodal mask (the same clip rendered without the wall)

Coordinates: metres, z up. "vx, vy, vz" are in the camera's yaw frame: vx to the right, vy away from the camera along
the floor, vz up. Direction is the floor angle atan2(vy, vx): 0 deg = right, 90 deg = away.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for cand in (HERE / "p19", HERE.parents[1] / "tutorials" / "part19_capstone_3d_spatial_interp"):
    if (cand / "scenes.py").exists():
        sys.path.insert(0, str(cand))
        break
import scenes as p19
from scenes import DT, FOCAL_PX, FRAMES, HEIGHT, WIDTH, Camera, _random_camera, _rng, _vec

SPEED_LO, SPEED_BIN, N_SPEED = 0.4, 0.15, 8  # 0.4-1.6 m/s in 8 bins
N_DIR = 16  # 22.5-degree bins
DIR_BIN = 360.0 / N_DIR
COLOURS = {
    "red": (0.85, 0.15, 0.12),
    "orange": (0.95, 0.55, 0.1),
    "yellow": (0.9, 0.85, 0.15),
    "green": (0.2, 0.7, 0.25),
    "blue": (0.15, 0.35, 0.85),
    "purple": (0.55, 0.2, 0.75),
}
COLOUR_NAMES = list(COLOURS)
TEXTURES = ("plain", "checker", "gradient", "dots")
SHAPES = ("sphere", "box")
GRAVITY, RESTITUTION = 9.81, 0.75
CONTEXT_FRAMES = 8
DEPTH_MIN, DEPTH_MAX = 2.0, 14.0
PX_MIN, PX_MAX = 12.0, 70.0


def split_of(seed: int, family: str = "motion") -> str:
    if family == "motion":
        return ("train", "train", "train", "train", "dev", "test")[seed % 6]
    return ("train", "train", "train", "dev", "test")[seed % 5]


def is_bounce(seed: int) -> bool:
    return seed % 10 == 9


def speed_bin(s: float) -> int:
    return int(np.clip((s - SPEED_LO) // SPEED_BIN, 0, N_SPEED - 1))


def dir_bin(theta_deg: float) -> int:
    return int((theta_deg % 360) // DIR_BIN)


def yaw_axes(camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    """World unit vectors of the camera's floor frame: right, and away (horizontal forward)."""
    y = math.radians(camera.yaw_deg)
    return np.array([math.cos(y), -math.sin(y), 0.0]), np.array([math.sin(y), math.cos(y), 0.0])


# --- MJCF with looks (textures, lights) ---------------------------------------------------------------------------


def look_assets(name: str, colour: tuple, texture: str) -> str:
    r, g, b = colour
    dark = (r * 0.45, g * 0.45, b * 0.45)
    if texture == "plain":
        return f'<material name="m_{name}" rgba="{r:.3f} {g:.3f} {b:.3f} 1" specular="0.1"/>'
    if texture == "checker":
        tex = f'<texture name="t_{name}" type="cube" builtin="checker" rgb1="{_vec(colour)}" rgb2="{_vec(dark)}" width="64" height="64"/>'
    elif texture == "gradient":
        tex = f'<texture name="t_{name}" type="cube" builtin="gradient" rgb1="{_vec(colour)}" rgb2="{_vec(dark)}" width="64" height="64"/>'
    else:  # dots
        tex = (
            f'<texture name="t_{name}" type="cube" builtin="flat" mark="random" random="0.12" rgb1="{_vec(colour)}" '
            f'markrgb="1 1 1" width="64" height="64"/>'
        )
    texrep = ' texrepeat="2 2"' if texture == "checker" else ""
    return tex + f'\n    <material name="m_{name}" texture="t_{name}"{texrep} specular="0.1"/>'


def build_mjcf(camera: Camera, objects: list[dict], floor_z: float, light: dict, walls: list[dict] = ()) -> str:
    """The earlier study's world (checker floor, gradient sky, no shadows, mocap bodies) with per-object materials and a
    randomised light. Geom 0 is the floor, objects 1..n in order, walls last."""
    assets, bodies = [], []
    for obj in objects:
        assets.append(look_assets(obj["name"], obj["colour"], obj["texture"]))
        yaw = math.radians(obj.get("yaw_deg", 0.0))
        quat = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        bodies.append(
            f'    <body name="{obj["name"]}" mocap="true" pos="{_vec(obj["pos"])}" quat="{_vec(quat)}">\n'
            f'      <geom name="{obj["name"]}" type="{obj["shape"]}" '
            f'size="{p19._geom_size(obj["shape"], obj["radius"])}" material="m_{obj["name"]}"/>\n    </body>'
        )
    for k, w in enumerate(walls):
        name = "wall" if k == 0 else f"wall{k + 1}"
        bodies.append(
            f'    <body name="{name}" mocap="true" pos="{_vec(w["pos"])}">\n'
            f'      <geom name="{name}" type="box" size="{_vec(w["half_size"])}" rgba="{_vec(w["rgba"])}"/>\n'
            f"    </body>"
        )
    amb, dif = light["ambient"], light["diffuse"]
    return f"""<mujoco model="n1_scene">
  <statistic extent="1" center="0 0 0"/>
  <visual>
    <global offwidth="{WIDTH}" offheight="{HEIGHT}"/>
    <map znear="0.05" zfar="40"/>
    <quality shadowsize="0"/>
    <headlight ambient="{amb:.3f} {amb:.3f} {amb:.3f}" diffuse="0.2 0.2 0.2" specular="0 0 0"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.75 0.82 0.9" rgb2="0.35 0.4 0.48" width="64" height="64"/>
    <texture name="checker" type="2d" builtin="checker" rgb1="0.56 0.56 0.54" rgb2="0.44 0.44 0.42" width="256" height="256"/>
    <material name="floor" texture="checker" texrepeat="20 20" reflectance="0"/>
    {chr(10).join("    " + a for a in assets).strip()}
  </asset>
  <worldbody>
    <light directional="true" dir="{_vec(light["dir"])}" diffuse="{dif:.3f} {dif:.3f} {dif:.3f}" specular="0 0 0" castshadow="false"/>
    <geom name="floor" type="plane" pos="0 0 {floor_z:.6f}" size="40 40 0.1" material="floor"/>
    {camera.mjcf()}
{chr(10).join(bodies)}
  </worldbody>
</mujoco>
"""


def random_look(rng) -> dict:
    light_dir = np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.2, 0.9), -1.0])
    return {
        "colour": COLOUR_NAMES[int(rng.integers(6))],
        "texture": TEXTURES[int(rng.integers(4))],
        "light": {
            "dir": (light_dir / np.linalg.norm(light_dir)).tolist(),
            "diffuse": float(rng.uniform(0.35, 0.75)),
            "ambient": float(rng.uniform(0.2, 0.45)),
        },
    }


# --- motion clips ---------------------------------------------------------------------------------------------------


def _floor_point(camera: Camera, u: float, depth: float, radius: float) -> np.ndarray:
    """World centre of an object resting on z = 0 whose centre projects to column u at planar depth `depth`."""
    r = camera.rotation
    x_c = (u - WIDTH / 2) * depth / FOCAL_PX
    y_c = (radius - camera.pos[2] - r[2, 0] * x_c + r[2, 2] * depth) / r[2, 1]
    v = HEIGHT / 2 - FOCAL_PX * y_c / depth
    return camera.backproject(u, v, depth)


def _bounce_heights(h0: float, vz0: float, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Height above rest and vertical velocity of a bouncing ball at times t (exact, bounce by bounce)."""
    hs, vs = [], []
    for tt in t:
        h, v, clock = h0, vz0, 0.0
        while True:
            disc = v * v + 2 * GRAVITY * h
            t_hit = (v + math.sqrt(max(disc, 0.0))) / GRAVITY
            if clock + t_hit >= tt:
                dt = tt - clock
                hs.append(h + v * dt - 0.5 * GRAVITY * dt * dt)
                vs.append(v - GRAVITY * dt)
                break
            clock += t_hit
            h, v = 0.0, RESTITUTION * math.sqrt(max(disc, 0.0))
            if v < 0.05:
                hs.append(0.0)
                vs.append(0.0)
                break
    return np.maximum(np.array(hs), 0.0), np.array(vs)


def motion_params(seed: int) -> dict:
    """Every random draw for motion clip `seed`. Speed and direction are drawn first, then the target pixel travel,
    independently; the start depth is solved to match that travel (the decorrelation)."""
    rng = _rng(seed, "n1motion")
    s_bin, d_bin = int(rng.integers(N_SPEED)), int(rng.integers(N_DIR))
    speed = SPEED_LO + SPEED_BIN * (s_bin + rng.uniform(0.02, 0.98))
    theta = DIR_BIN * (d_bin + rng.uniform(0.02, 0.98))
    shape = SHAPES[int(rng.integers(2))]
    look = random_look(rng)
    rho = rng.uniform(18, 26)  # pixel radius at the start depth
    yaw = float(rng.uniform(0, 90))
    bounce = None
    if is_bounce(seed):
        bounce = {"h0": float(rng.uniform(0.3, 0.8)), "vz0": float(rng.uniform(-1.0, 1.0))}
    t = np.arange(FRAMES) * DT
    depths = np.linspace(DEPTH_MIN, DEPTH_MAX, 121)

    def travel(camera, u0, depth, spd):
        p = {
            "camera": camera,
            "u0": u0,
            "depth0": depth,
            "radius": rho * depth / FOCAL_PX,
            "speed": spd,
            "theta": theta,
            "bounce": None,
        }
        uv = np.array([camera.project(x) for x in _centres(p, t)[0][[0, -1]]])
        return float(np.linalg.norm(uv[-1] - uv[0]))

    for _attempt in range(400):
        camera = _random_camera(rng)
        u0 = rng.uniform(70, 186)
        # The band of pixel travels that EVERY speed (0.4-1.6 m/s) can reach in [DEPTH_MIN, DEPTH_MAX] for this camera,
        # start column and direction. It does not depend on this clip's speed, so drawing the target travel from it
        # keeps pixel travel independent of 3D speed (the decorrelation).
        lo = max(PX_MIN, travel(camera, u0, DEPTH_MAX, SPEED_LO + N_SPEED * SPEED_BIN))
        hi = min(PX_MAX, travel(camera, u0, DEPTH_MIN, SPEED_LO))
        if hi - lo < 4:
            continue
        target_px = rng.uniform(lo, hi)
        # Accept the layout only if it works for the slowest, a middle and the fastest speed as well as this one, so
        # that whether a layout is kept never depends on this clip's speed (rejection would otherwise re-correlate
        # speed and pixel travel).
        solved = {}
        for spd in (SPEED_LO, SPEED_LO + N_SPEED * SPEED_BIN / 2, SPEED_LO + N_SPEED * SPEED_BIN, speed):
            curve = np.array([travel(camera, u0, d, spd) for d in depths])
            k = int(np.argmin(np.abs(curve - target_px)))
            q = {
                "camera": camera,
                "u0": float(u0),
                "depth0": float(depths[k]),
                "radius": float(rho * depths[k] / FOCAL_PX),
                "speed": float(spd),
                "theta": float(theta),
                "bounce": None,
                "shape": shape,
            }
            solved[spd] = (abs(curve[k] - target_px) <= 2.0 and _in_frame(q, _centres(q, t)[0]), float(depths[k]))
        if not all(ok for ok, _ in solved.values()):
            continue
        depth0 = solved[speed][1]
        p = {
            "camera": camera,
            "u0": float(u0),
            "depth0": depth0,
            "radius": float(rho * depth0 / FOCAL_PX),
            "speed": float(speed),
            "theta": float(theta),
            "bounce": bounce,
            "shape": shape,
        }
        if not _in_frame(p, _centres(p, t)[0]):
            continue  # only bounce clips can fail here (their height is not in the check above)
        p.update(
            seed=seed,
            s_bin=s_bin,
            d_bin=d_bin,
            yaw_deg=yaw,
            target_px=float(target_px),
            rho=float(rho),
            px_band=[float(lo), float(hi)],
            **look,
        )
        return p
    raise RuntimeError(f"no motion layout for seed {seed}")


def _centres(p: dict, t: np.ndarray, target: tuple[float, float] | None = None):
    camera = p["camera"]
    right, away = yaw_axes(camera)
    start = _floor_point(camera, p["u0"], p["depth0"], p["radius"])
    th = math.radians(p["theta"])
    v_world = p["speed"] * (math.cos(th) * right + math.sin(th) * away)
    vel = np.tile(v_world, (len(t), 1))
    centres = start + np.outer(t, v_world)
    if p.get("bounce"):
        h, vz = _bounce_heights(p["bounce"]["h0"], p["bounce"]["vz0"], t)
        centres[:, 2] += h
        vel[:, 2] = vz
    if target is not None:
        ds, dd = target
        k = CONTEXT_FRAMES
        th2 = math.radians(p["theta"] + dd)
        v2 = (p["speed"] + ds) * (math.cos(th2) * right + math.sin(th2) * away)
        centres[k:] = centres[k - 1] + np.outer(t[k:] - t[k - 1], v2)
        vel[k:] = v2
    return centres, vel


def _in_frame(p: dict, centres: np.ndarray, margin: float = 3.0) -> bool:
    camera = p["camera"]
    for c in centres:
        d = camera.depth(c)
        if d < 1.5:
            return False
        u, v = camera.project(c)
        reach = FOCAL_PX * p["radius"] / d * (1.45 if p.get("shape") == "box" else 1.0)
        if not (reach + margin <= u <= WIDTH - reach - margin and reach + margin <= v <= HEIGHT - reach - margin):
            return False
    return True


def motion_trajectory(p: dict, target: tuple[float, float] | None = None) -> dict:
    """Centres, world velocities and camera-yaw-frame velocities (vx right, vy away, vz up) per frame."""
    t = np.arange(FRAMES) * DT
    centres, vel = _centres(p, t, target)
    right, away = yaw_axes(p["camera"])
    v_cam = np.stack([vel @ right, vel @ away, vel[:, 2]], axis=1)
    return {
        "centres": centres,
        "vel_world": vel,
        "vel": v_cam,
        "depths": np.array([p["camera"].depth(c) for c in centres]),
        "pixels": np.array([p["camera"].project(c) for c in centres]),
        "valid": _in_frame(p, centres),
    }


def render_motion(p: dict, traj: dict) -> tuple[np.ndarray, np.ndarray]:
    """(rgb (16, 256, 256, 3) uint8, object mask (16, 256, 256) bool)."""
    obj = {
        "name": "obj",
        "shape": p["shape"],
        "radius": p["radius"],
        "colour": COLOURS[p["colour"]],
        "texture": p["texture"],
        "pos": traj["centres"][0],
        "yaw_deg": p["yaw_deg"],
    }
    floor_z = float(min(0.0, p["camera"].pos[2] - 0.5))
    mjcf = build_mjcf(p["camera"], [obj], floor_z, p["light"])
    rgb, _depth, seg, ids = p19.render_frames(mjcf, [{"obj": c} for c in traj["centres"]])
    return rgb, seg == ids["obj"]


def motion_meta(p: dict) -> dict:
    """JSON-safe copy of the draws."""
    out = {k: v for k, v in p.items() if k != "camera"}
    out["camera"] = p["camera"].as_dict()
    return out


# --- permanence clips -----------------------------------------------------------------------------------------------


def permanence_clip(seed: int) -> dict:
    """A sphere rolling sideways on the floor behind a wall, fully hidden for 4-8 frames, and the same clip rendered
    without the wall. Returns rgb, visible mask, amodal mask, labels."""
    rng = _rng(seed, "n1perm")
    look = random_look(rng)
    for _attempt in range(300):
        camera = Camera(
            pos=(float(rng.uniform(-0.2, 0.2)), 0.0, float(rng.uniform(1.0, 1.4))),
            pitch_deg=float(rng.uniform(-12, -6)),
        )
        depth_b = float(rng.uniform(3.5, 4.5))
        rho = float(rng.uniform(11, 14))
        speed = float(rng.uniform(1.0, 1.6))
        step = speed * DT * FOCAL_PX / depth_b  # pixels per frame
        left_to_right = bool(rng.integers(2))
        h_start, n_hidden = int(rng.integers(4, 7)), int(rng.integers(4, 9))
        radius = rho * depth_b / FOCAL_PX
        cols = 128 + step * (np.arange(FRAMES) - (h_start + (n_hidden - 1) / 2))  # hidden span centred on the image
        if not left_to_right:
            cols = 256 - cols
        lo_col = min(cols[h_start], cols[h_start + n_hidden - 1]) - rho - 1.5
        hi_col = max(cols[h_start], cols[h_start + n_hidden - 1]) + rho + 1.5
        r = camera.rotation
        y_c = (radius - camera.pos[2] + r[2, 2] * depth_b) / r[2, 1]
        row = HEIGHT / 2 - FOCAL_PX * y_c / depth_b
        centres = np.array([camera.backproject(c, row, depth_b) for c in cols])
        centres[:, 2] = radius
        depth_w = depth_b - float(rng.uniform(1.0, 1.5))
        # the wall's edges are the rays through the ball's hidden-span edges, cut at the wall's depth
        lo = camera.backproject(lo_col, row, depth_w)
        hi = camera.backproject(hi_col, row, depth_w)
        ctr = (lo + hi) / 2
        wall = {
            "pos": np.array([ctr[0], ctr[1], 0.55]),
            "half_size": np.array([abs(hi[0] - lo[0]) / 2, 0.05, 0.55]),
            "rgba": (0.5, 0.42, 0.33, 1.0),
        }
        ball = {
            "name": "obj",
            "shape": "sphere",
            "radius": radius,
            "colour": COLOURS[look["colour"]],
            "texture": look["texture"],
            "pos": centres[0],
        }
        frames = [{"obj": c} for c in centres]
        rgb, _d, seg, ids = p19.render_frames(build_mjcf(camera, [ball], 0.0, look["light"], [wall]), frames)
        _rgb2, _d2, seg2, ids2 = p19.render_frames(build_mjcf(camera, [ball], 0.0, look["light"]), frames)
        vis, amodal = seg == ids["obj"], seg2 == ids2["obj"]
        vis_px, am_px = vis.sum(axis=(1, 2)), amodal.sum(axis=(1, 2))
        hidden = vis_px < 0.1 * np.maximum(am_px, 1)
        hidden_frames = np.flatnonzero(hidden)
        if am_px.min() < 0.8 * am_px.max() or not (4 <= hidden.sum() <= 8):
            continue
        if (
            hidden_frames.max() - hidden_frames.min() + 1 != hidden.sum()
            or vis_px[0] < 0.9 * am_px[0]
            or vis_px[-1] < 0.9 * am_px[-1]
        ):
            continue
        right, away = yaw_axes(camera)
        vel_world = np.tile((centres[-1] - centres[0]) / (DT * (FRAMES - 1)), (FRAMES, 1))
        labels = {
            "family": "perm",
            "seed": seed,
            "camera": camera.as_dict(),
            "radius": radius,
            "speed": speed,
            "left_to_right": left_to_right,
            "hidden": hidden.tolist(),
            "centres": centres.tolist(),
            "vel": np.stack([vel_world @ right, vel_world @ away, vel_world[:, 2]], 1).tolist(),
            "depths": [camera.depth(c) for c in centres],
            "shape": "sphere",
            "yaw_deg": 0.0,
            "wall": {"pos": wall["pos"].tolist(), "half_size": wall["half_size"].tolist()},
            "rho": rho,
            "step_px": step,
            "depth_b": depth_b,
            **look,
        }
        return {
            "rgb": rgb,
            "vis": vis,
            "amodal": amodal,
            "labels": labels,
            "_params": {"camera": camera, "centres": centres, "ball": ball, "wall": wall, "look": look},
        }
    raise RuntimeError(f"no permanence layout for seed {seed}")


def permanence_counterfactual(clip: dict, d_speed: float) -> dict:
    """The same permanence clip for frames 0-7, then the ball moves `d_speed` m/s faster from frame 7 on (W2 hidden
    check). Returns rgb, visible and amodal masks of the counterfactual."""
    pr = clip["_params"]
    centres = pr["centres"].copy()
    step = centres[1] - centres[0]
    speed = clip["labels"]["speed"]
    k = CONTEXT_FRAMES
    centres[k:] = centres[k - 1] + np.outer(np.arange(1, FRAMES - k + 1), step * (speed + d_speed) / speed)
    frames = [{"obj": c} for c in centres]
    camera, look = pr["camera"], pr["look"]
    rgb, _d, seg, ids = p19.render_frames(build_mjcf(camera, [pr["ball"]], 0.0, look["light"], [pr["wall"]]), frames)
    _r, _d2, seg2, ids2 = p19.render_frames(build_mjcf(camera, [pr["ball"]], 0.0, look["light"]), frames)
    return {"rgb": rgb, "vis": seg == ids["obj"], "amodal": seg2 == ids2["obj"], "centres": centres}


# --- per-tubelet labels and shortcut cues ----------------------------------------------------------------------------


def frame_cues(rgb: np.ndarray, vis: np.ndarray) -> dict:
    """Per-frame picture cues from the visible mask: centroid (col, row), area, brightness."""
    cols, rows, area, bright = [], [], [], []
    for f in range(len(vis)):
        r, c = np.nonzero(vis[f])
        area.append(int(r.size))
        if r.size:
            cols.append(c.mean())
            rows.append(r.mean())
            bright.append(float(rgb[f][vis[f]].mean()))
        else:
            cols.append(np.nan)
            rows.append(np.nan)
            bright.append(np.nan)
    return {"col": np.array(cols), "row": np.array(rows), "area": np.array(area, float), "bright": np.array(bright)}


def tubelet_rows(
    labels_vel: np.ndarray, depths: np.ndarray, hidden_f: np.ndarray, cues: dict, look: dict, shape: str
) -> list[dict]:
    """One dict per tubelet t (frames 2t, 2t+1): physics labels and shortcut cues (see PREREG.md)."""
    rows = []
    col, row, area, bright = cues["col"], cues["row"], cues["area"], cues["bright"]
    fill = {
        k: float(np.nanmean(v)) if np.isfinite(v).any() else 0.0
        for k, v in (("col", col), ("row", row), ("bright", bright))
    }
    for t in range(FRAMES // 2):
        f0, f1 = 2 * t, 2 * t + 1
        v = labels_vel[[f0, f1]].mean(axis=0)
        theta = math.atan2(v[1], v[0])
        a, b = max(f0 - 1, 0), min(f1 + 1, FRAMES - 1)
        dcol, drow = (col[b] - col[a]) / (b - a), (row[b] - row[a]) / (b - a)
        pix_ok = np.isfinite(dcol) and np.isfinite(drow)
        pspeed = float(math.hypot(dcol, drow)) if pix_ok else 0.0
        pdir = math.atan2(-drow, dcol) if pix_ok and pspeed > 1e-6 else 0.0
        hid = bool(hidden_f[f0] and hidden_f[f1])
        r = {
            "t": t,
            "vx": float(v[0]),
            "vy": float(v[1]),
            "vz": float(v[2]),
            "speed": float(np.linalg.norm(v)),
            "dir_cos": math.cos(theta),
            "dir_sin": math.sin(theta),
            "theta": theta,
            "depth": float(depths[[f0, f1]].mean()),
            "hidden": float(hid),
            "row": float(np.nanmean(row[[f0, f1]])) if np.isfinite(row[[f0, f1]]).any() else fill["row"],
            "col": float(np.nanmean(col[[f0, f1]])) if np.isfinite(col[[f0, f1]]).any() else fill["col"],
            "area": float(area[[f0, f1]].mean()),
            "area_change": float(math.log(max(area[b], 1) / max(area[a], 1))),
            "pix_speed": pspeed,
            "pix_dir_cos": math.cos(pdir) if pix_ok else 0.0,
            "pix_dir_sin": math.sin(pdir) if pix_ok else 0.0,
            "bright": float(np.nanmean(bright[[f0, f1]])) if np.isfinite(bright[[f0, f1]]).any() else fill["bright"],
            "colour": COLOUR_NAMES.index(look["colour"]),
            "texture": TEXTURES.index(look["texture"]),
            "shape": SHAPES.index(shape),
        }
        rows.append(r)
    return rows

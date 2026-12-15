"""
Matched possible / impossible MuJoCo clips for vlm-impossible-physics.

Each base scene (one integer seed) is rendered twice: a POSSIBLE clip and an IMPOSSIBLE clip. The two share the camera,
the objects, the walls and every frame before the violation frame `v`, byte for byte; they differ from frame `v` on.
`v` is drawn uniformly from frames 5-12 of 16.

Five violation types (the base scene's seed decides its layout; its type is fixed by the caller):

    through_wall  a ball rolls into a solid block. Possible: it bounces back. Impossible: it passes through.
    teleport      a ball rolls along the floor. Possible: it keeps rolling. Impossible: at frame v it jumps 3-4 of its
                  own diameters (in the world and in the picture) and rolls on from there.
    vanish        a ball rolls behind a front wall. Possible: it comes out the other side. Impossible: it never does.
                  v = the first frame where the possible ball shows again.
    gravity       a ball falls (dropped or after a small toss). Possible: it keeps falling and bounces on the floor.
                  Impossible: from between frames v-1 and v the acceleration points up, so it slows and rises.
    identity      an object rolls behind a front wall. Possible: the same object comes out. Impossible: an object
                  of another colour, another shape, or both comes out. v as in vanish.

Every scene also gets 0-2 distractor objects (static or slowly rolling) that never come near the main object in the
picture, so "how many things move" says nothing about the label.

All objects are mocap bodies placed by hand each frame (no physics engine forces), so the trajectories are exactly the
ones written here. The rendering helpers come from an earlier generator, vendored in p19_scenes.py.
"""

from __future__ import annotations

import colorsys
import hashlib
import math
from dataclasses import dataclass

import numpy as np

from p19_scenes import DT, FOCAL_PX, FRAMES, HEIGHT, WIDTH, Camera, _color, build_mjcf, render_frames

TYPES = ("through_wall", "teleport", "vanish", "gravity", "identity")
SHAPES = ("sphere", "box", "cylinder")
G = 9.81
V_RANGE = (5, 12)  # violation frame, inclusive
MARGIN = 4  # pixels kept between an object's silhouette and the picture edge


@dataclass
class Pair:
    seed: int
    vtype: str
    v: int
    possible: np.ndarray  # (16, 256, 256, 3) uint8
    impossible: np.ndarray
    seg_possible: np.ndarray  # (16, 256, 256) int32
    seg_impossible: np.ndarray
    labels: dict


def _rng(seed: int, vtype: str) -> np.random.Generator:
    tag = int(hashlib.md5(f"n2/{vtype}".encode()).hexdigest()[:8], 16)
    return np.random.default_rng([seed, tag])


def _camera(rng) -> Camera:
    return Camera(
        pos=(float(rng.uniform(-0.3, 0.3)), 0.0, float(rng.uniform(1.0, 1.6))),
        pitch_deg=float(rng.uniform(-14, -6)),
        yaw_deg=float(rng.uniform(-6, 6)),
    )


def _far(camera: Camera) -> np.ndarray:
    """A spot behind the camera: anything put here is out of the picture."""
    return np.asarray(camera.pos) + np.array([0.0, -30.0, 0.0])


def _in_frame(camera: Camera, centers: np.ndarray, radius: float, reach: float = 1.0) -> bool:
    for c in centers:
        d = camera.depth(c)
        if d < 1.0:
            return False
        u, v = camera.project(c)
        r = FOCAL_PX * radius * reach / d
        if not (r + MARGIN <= u <= WIDTH - r - MARGIN and r + MARGIN <= v <= HEIGHT - r - MARGIN):
            return False
    return True


def _pix(camera: Camera, centers: np.ndarray) -> np.ndarray:
    return np.array([camera.project(c) for c in centers])


def _shift_hue(rgba, rng) -> tuple:
    h, s, v = colorsys.rgb_to_hsv(*rgba[:3])
    h = (h + rng.uniform(0.33, 0.67)) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (float(r), float(g), float(b), 1.0)


def _distractors(
    rng, camera: Camera, main_paths: list[np.ndarray], main_radius: float, walls_px: list, n: int
) -> list[dict]:
    """Up to n distractors (static or slow rollers) that stay well away from every main-object position and from
    every wall's picture box, in every frame of both clips."""
    out = []
    main_px = np.concatenate([_pix(camera, p) for p in main_paths])
    main_r = max(FOCAL_PX * main_radius / camera.depth(c) for p in main_paths for c in p)
    t = np.arange(FRAMES) * DT
    for _ in range(n):
        for _try in range(60):
            radius = float(rng.uniform(0.12, 0.25))
            shape = SHAPES[int(rng.integers(3))]
            start = np.array([rng.uniform(-2.0, 2.0), rng.uniform(3.5, 7.5), radius])
            vel = np.zeros(3)
            if rng.random() < 0.5:
                ang = rng.uniform(0, 2 * math.pi)
                vel = np.array([math.cos(ang), math.sin(ang), 0.0]) * rng.uniform(0.2, 0.6)
            path = start + np.outer(t, vel)
            reach = 1.45 if shape == "box" else 1.15
            if not _in_frame(camera, path, radius, reach):
                continue
            px = _pix(camera, path)
            rpx = max(FOCAL_PX * radius * reach / camera.depth(c) for c in path)
            d = np.linalg.norm(px[:, None, :] - main_px[None, :, :], axis=-1).min()
            if d < rpx + main_r * 1.45 + 8:
                continue
            ok = True
            for u0, v0, u1, v1 in walls_px:
                if (
                    (px[:, 0] + rpx + 8 > u0).any()
                    and (px[:, 0] - rpx - 8 < u1).any()
                    and (px[:, 1] + rpx + 8 > v0).any()
                    and (px[:, 1] - rpx - 8 < v1).any()
                ):
                    ok = False
                    break
            for o in out:
                opx = _pix(camera, o["path"])
                orpx = max(FOCAL_PX * o["radius"] * 1.45 / camera.depth(c) for c in o["path"])
                if np.linalg.norm(px - opx, axis=-1).min() < rpx + orpx + 6:
                    ok = False
            if not ok:
                continue
            out.append(
                {
                    "name": f"d{len(out)}",
                    "shape": shape,
                    "radius": radius,
                    "rgba": _color(rng),
                    "pos": path[0],
                    "yaw_deg": float(rng.uniform(0, 90)),
                    "path": path,
                }
            )
            break
    return out


def _wall_px(camera: Camera, w: dict) -> tuple[float, float, float, float]:
    """Picture bounding box (u0, v0, u1, v1) of a box wall from its 8 corners."""
    c, h = np.asarray(w["pos"]), np.asarray(w["half_size"])
    pts = [camera.project(c + h * np.array([sx, sy, sz])) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    us, vs = [p[0] for p in pts], [p[1] for p in pts]
    return min(us), min(vs), max(us), max(vs)


# --- the five layouts: each returns (camera, objects, walls, frames_possible, frames_impossible, info) ------------


def _roll_speed_px(rng) -> float:
    return float(rng.uniform(9, 13))


def _through_wall(rng, v: int):
    t = np.arange(FRAMES) * DT
    for _ in range(3000):
        camera = _camera(rng)
        depth = float(rng.uniform(3.0, 4.0))
        radius = float(rng.uniform(0.2, 0.28))
        y = camera.pos[1] + depth
        s_px = float(rng.uniform(9, 20))
        u_world = s_px * depth / FOCAL_PX / DT  # m/s
        direction = 1 if rng.random() < 0.5 else -1
        half = np.array([float(rng.uniform(0.1, 0.18)), float(rng.uniform(0.35, 0.6)), 0.0])
        half[2] = float(rng.uniform(1.4, 2.0)) * radius
        xw = float(rng.uniform(-0.4, 0.4))
        wall = {"pos": np.array([xw, y, half[2]]), "half_size": half, "rgba": _color(rng)}
        x_contact = xw - direction * (half[0] + radius)
        t_c = (v - 1 + float(rng.uniform(0.2, 0.8))) * DT
        e = float(rng.uniform(0.5, 0.8))
        x_poss = np.where(
            t < t_c, x_contact - direction * u_world * (t_c - t), x_contact - direction * e * u_world * (t - t_c)
        )
        x_imp = x_contact - direction * u_world * (t_c - t)
        poss = np.stack([x_poss, np.full(FRAMES, y), np.full(FRAMES, radius)], 1)
        imp = np.stack([x_imp, np.full(FRAMES, y), np.full(FRAMES, radius)], 1)
        # the impossible ball must come (at least half) out of the far side by frame 15, and stay in the picture
        far_face = xw + direction * half[0]
        if direction * (imp[-1, 0] - far_face) < 0.25 * radius:  # its centre is past the far face by the last frame
            continue
        if not (_in_frame(camera, poss, radius) and _in_frame(camera, imp, radius)):
            continue
        obj = {"name": "obj0", "shape": "sphere", "radius": radius, "rgba": _color(rng), "pos": poss[0]}
        return (
            camera,
            [obj],
            [wall],
            [{"obj0": p} for p in poss],
            [{"obj0": p} for p in imp],
            {"radius": radius, "paths": [poss, imp], "t_contact": t_c, "restitution": e},
        )
    raise RuntimeError("through_wall: no layout")


def _teleport(rng, v: int):
    t = np.arange(FRAMES) * DT
    for _ in range(400):
        camera = _camera(rng)
        depth = float(rng.uniform(3.5, 5.0))
        radius = float(rng.uniform(0.15, 0.22))
        s_px = float(rng.uniform(5, 9))
        speed = s_px * depth / FOCAL_PX / DT
        ang = rng.uniform(-0.35, 0.35) + (0 if rng.random() < 0.5 else math.pi)  # mostly sideways
        vel = np.array([math.cos(ang), math.sin(ang), 0.0]) * speed
        start = np.array([rng.uniform(-1.5, 1.5), camera.pos[1] + depth, radius])
        poss = start + np.outer(t, vel)
        jang = rng.uniform(0, 2 * math.pi)
        jump = np.array([math.cos(jang), math.sin(jang), 0.0]) * 2 * radius * float(rng.uniform(3.0, 3.6))
        imp = poss.copy()
        imp[v:] += jump
        px_jump = np.linalg.norm(np.array(camera.project(imp[v])) - np.array(camera.project(poss[v])))
        px_diam = 2 * FOCAL_PX * radius / camera.depth(poss[v])
        if px_jump < 3 * px_diam:
            continue
        if not (_in_frame(camera, poss, radius) and _in_frame(camera, imp, radius)):
            continue
        obj = {"name": "obj0", "shape": "sphere", "radius": radius, "rgba": _color(rng), "pos": poss[0]}
        return (
            camera,
            [obj],
            [],
            [{"obj0": p} for p in poss],
            [{"obj0": p} for p in imp],
            {
                "radius": radius,
                "paths": [poss, imp],
                "jump_m": jump.tolist(),
                "jump_px": float(px_jump),
                "jump_diameters_px": float(px_jump / px_diam),
            },
        )
    raise RuntimeError("teleport: no layout")


def _bounce_height(z0: float, vz0: float, t: float, radius: float, e: float) -> float:
    """Height at time t of a ball under gravity that bounces on the floor (centre at z = radius) with restitution e."""
    z, vz, clock = z0, vz0, 0.0
    for _ in range(50):
        a, b, c = -0.5 * G, vz, z - radius  # z + vz s - G s^2 / 2 = radius
        disc = b * b - 4 * a * c
        s_hit = (-b - math.sqrt(max(disc, 0.0))) / (2 * a)
        if clock + s_hit >= t:
            s = t - clock
            return z + vz * s - 0.5 * G * s * s
        clock += s_hit
        vz = -(vz - G * s_hit) * e
        z = radius
        if vz < 0.05:
            return radius
    return radius


def _gravity(rng, v: int):
    t = np.arange(FRAMES) * DT
    for _ in range(4000):
        camera = Camera(
            pos=(float(rng.uniform(-0.3, 0.3)), 0.0, float(rng.uniform(1.2, 1.8))),
            pitch_deg=float(rng.uniform(-4, 4)),
            yaw_deg=float(rng.uniform(-6, 6)),
        )
        depth = float(rng.uniform(5.0, 6.5))
        radius = float(rng.uniform(0.2, 0.28))
        t_s = (v - 1 + float(rng.uniform(0.2, 0.8))) * DT
        t_apex = float(rng.uniform(0.0, max(0.0, t_s - 2 * DT)))
        vz0 = G * t_apex
        z0 = float(rng.uniform(1.5, 4.5))
        vx = float(rng.uniform(-0.6, 0.6))
        x0 = float(rng.uniform(-1.2, 1.2))
        y = camera.pos[1] + depth
        z_free = z0 + vz0 * t - 0.5 * G * t**2
        z_at_s = z0 + vz0 * t_s - 0.5 * G * t_s**2
        vz_s = vz0 - G * t_s
        if z_at_s < radius + 0.4 or vz_s > -0.3:
            continue
        e = float(rng.uniform(0.45, 0.7))
        z_poss = np.array([_bounce_height(z0, vz0, ti, radius, e) for ti in t])
        dt_after = np.clip(t - t_s, 0, None)
        z_imp = np.where(t < t_s, z_free, z_at_s + vz_s * dt_after + 0.5 * G * dt_after**2)
        if not np.allclose(z_poss[t < t_s], z_free[t < t_s]):
            continue  # it touched the floor before the switch
        x = x0 + vx * t
        poss = np.stack([x, np.full(FRAMES, y), z_poss], 1)
        imp = np.stack([x, np.full(FRAMES, y), z_imp], 1)
        if not (_in_frame(camera, poss, radius) and _in_frame(camera, imp, radius)):
            continue
        if not _in_frame(camera, np.array([[x0, y, radius]]), radius):  # the floor contact is in the picture
            continue
        obj = {"name": "obj0", "shape": "sphere", "radius": radius, "rgba": _color(rng), "pos": poss[0]}
        return (
            camera,
            [obj],
            [],
            [{"obj0": p} for p in poss],
            [{"obj0": p} for p in imp],
            {"radius": radius, "paths": [poss, imp], "t_switch": t_s, "t_apex": t_apex, "restitution": e},
        )
    raise RuntimeError("gravity: no layout")


def _behind_wall(rng, v: int, vtype: str):
    """An object rolls sideways behind a front wall; possible = it comes out, impossible = vanish / identity."""
    for _ in range(3000):
        camera = _camera(rng)
        depth = float(rng.uniform(3.0, 4.0))
        radius = float(rng.uniform(0.16, 0.22))
        shape = SHAPES[int(rng.integers(3))] if vtype == "identity" else "sphere"
        rho = FOCAL_PX * radius / depth * (1.45 if shape == "box" else 1.15 if shape == "cylinder" else 1.0)
        s = float(rng.uniform(8, (WIDTH - 2 * rho - 2 * MARGIN - 6) / (FRAMES - 1)))
        k = int(rng.integers(1, 4))  # frames fully hidden before v
        if v - k < 2:
            continue
        c0 = rho + MARGIN + float(rng.uniform(0, 6))
        cols = c0 + s * np.arange(FRAMES)
        b = cols[v - 1] + rho + s * float(rng.uniform(0.2, 0.8))  # far edge: hidden at v-1, peeks out at v
        a = cols[v - k] - rho - s * float(rng.uniform(0.2, 0.8))  # near edge: hidden from v-k on
        if cols[0] + 0.4 * rho >= a:  # must start (mostly) visible
            continue
        if cols[-1] + rho + MARGIN > WIDTH:
            continue
        if rng.integers(2) == 1:
            cols, (a, b) = WIDTH - cols, (WIDTH - b, WIDTH - a)
        r = camera.rotation
        y_c = (radius - camera.pos[2] + r[2, 2] * depth) / r[2, 1]
        row = HEIGHT / 2 - FOCAL_PX * y_c / depth
        centers = np.array([camera.backproject(c, row, depth) for c in cols])
        centers[:, 2] = radius
        d_wall = depth - float(rng.uniform(0.8, 1.2))
        lo, hi = camera.backproject(a, row, d_wall), camera.backproject(b, row, d_wall)
        wall_h = float(rng.uniform(0.55, 0.75))
        wall = {
            "pos": np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, wall_h]),
            "half_size": np.array([abs(hi[0] - lo[0]) / 2, 0.05, wall_h]),
            "rgba": _color(rng),
        }
        rgba = _color(rng)
        obj = {
            "name": "obj0",
            "shape": shape,
            "radius": radius,
            "rgba": rgba,
            "pos": centers[0],
            "yaw_deg": float(rng.uniform(0, 90)),
        }
        objects = [obj]
        change = None
        far = _far(camera)
        if vtype == "identity":
            change = ["colour", "shape", "both"][int(rng.integers(3))]
            alt_shape = shape if change == "colour" else [x for x in SHAPES if x != shape][int(rng.integers(2))]
            alt_rgba = rgba if change == "shape" else _shift_hue(rgba, rng)
            objects.append(
                {
                    "name": "obj1",
                    "shape": alt_shape,
                    "radius": radius,
                    "rgba": alt_rgba,
                    "pos": far,
                    "yaw_deg": obj["yaw_deg"],
                }
            )
        if vtype == "vanish":
            poss = [{"obj0": c} for c in centers]
            imp = [{"obj0": c if f < v else far} for f, c in enumerate(centers)]
        else:
            poss = [{"obj0": c, "obj1": far} for c in centers]
            imp = [{"obj0": c if f < v else far, "obj1": far if f < v else c} for f, c in enumerate(centers)]
        info = {
            "radius": radius,
            "paths": [centers],
            "wall_cols": [float(a), float(b)],
            "hidden_frames": k,
            "shape": shape,
            "change": change,
        }
        return camera, objects, [wall], poss, imp, info
    raise RuntimeError(f"{vtype}: no layout")


LAYOUTS = {
    "through_wall": _through_wall,
    "teleport": _teleport,
    "gravity": _gravity,
    "vanish": lambda rng, v: _behind_wall(rng, v, "vanish"),
    "identity": lambda rng, v: _behind_wall(rng, v, "identity"),
}


def make_pair(seed: int, vtype: str, max_tries: int = 30) -> Pair:
    """Render one matched pair and check it: frames before v byte-identical, frame v different, and for the
    behind-the-wall types, the object fully hidden for the frames just before v and visible at v (possible clip)."""
    rng = _rng(seed, vtype)
    v = int(rng.integers(V_RANGE[0], V_RANGE[1] + 1))
    for attempt in range(max_tries):
        camera, objects, walls, fp, fi, info = LAYOUTS[vtype](rng, v)
        walls_px = [_wall_px(camera, w) for w in walls]
        dist = _distractors(rng, camera, info["paths"], info["radius"], walls_px, int(rng.integers(0, 3)))
        all_objects = objects + [{k: o[k] for k in ("name", "shape", "radius", "rgba", "pos", "yaw_deg")} for o in dist]
        for f in range(FRAMES):
            for o in dist:
                fp[f][o["name"]] = o["path"][f]
                fi[f][o["name"]] = o["path"][f]
        mjcf = build_mjcf(camera, all_objects, 0.0, walls or None)
        rgb_p, _, seg_p, ids = render_frames(mjcf, fp)
        rgb_i, _, seg_i, _ = render_frames(mjcf, fi)
        main_ids = [ids["obj0"]] + ([ids["obj1"]] if "obj1" in ids else [])
        vis_p = [int(np.isin(s, main_ids).sum()) for s in seg_p]
        vis_i = [int(np.isin(s, main_ids).sum()) for s in seg_i]
        ok = bool((rgb_p[:v] == rgb_i[:v]).all()) and not bool((rgb_p[v] == rgb_i[v]).all())
        if vtype in ("vanish", "identity"):
            k = info["hidden_frames"]
            ok = ok and all(vis_p[f] == 0 for f in range(v - k, v)) and vis_p[v] > 0
            ok = ok and vis_p[0] >= 0.6 * max(vis_p) and vis_p[-1] >= 0.8 * max(vis_p)
        else:
            ok = ok and min(vis_p) > 0
            if vtype != "through_wall":  # the through-wall ball may be inside the block for a frame
                ok = ok and min(vis_i) > 0
        if ok:
            labels = {
                "seed": seed,
                "vtype": vtype,
                "v": v,
                "tubelet": v // 2,
                "camera": camera.as_dict(),
                "n_distractors": len(dist),
                "n_moving_distractors": int(sum(float(np.ptp(o["path"], 0).max()) > 0 for o in dist)),
                "visible_possible": vis_p,
                "visible_impossible": vis_i,
                "attempt": attempt,
                **{
                    k: (val.tolist() if isinstance(val, np.ndarray) else val) for k, val in info.items() if k != "paths"
                },
            }
            return Pair(seed, vtype, v, rgb_p, rgb_i, seg_p, seg_i, labels)
    raise RuntimeError(f"no valid pair for seed {seed} type {vtype}")

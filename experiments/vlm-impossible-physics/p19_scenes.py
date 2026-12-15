# Vendored so this experiment keeps working if the shared file changes. Only Camera, build_mjcf, render_frames and _color are used.
"""
The scene generator: MuJoCo worlds written as MJCF text, rendered to RGB, metric depth and per-object
segmentation, with exact 3D labels for every object in every frame.

Three families, each built from one integer seed:

    depth_scene(seed, split)   one frame, three objects; the depth lesson (03) probes "how far is each object?"
    motion_clip(seed, split)   16 frames, one ball moving in 3D; the motion lesson (04)
    quadruplet(seed)           four 16-frame clips of an object behind a wall; the permanence lesson (05)

Each family randomizes the scene parameters that would let a shortcut fake the answer. The
`split` picks how much is randomized, so the confound audit can show a split where a cue works and one where it
cannot.

Coordinates: metres, z up. The camera looks roughly along +y. "Depth" always means planar camera depth: the distance
from the camera's image plane along its viewing axis, which is what MuJoCo's depth buffer stores.

Nothing here imports torch. Rendering uses MuJoCo's offscreen OpenGL context (CGL on macOS).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

WIDTH = HEIGHT = 256
"""Renders are exactly V-JEPA 2's crop size, so the 16 x 16 patch grid maps to pixels with no resize."""
FOVY_DEG = 45.0
FOCAL_PX = (HEIGHT / 2) / math.tan(math.radians(FOVY_DEG) / 2)
"""Focal length in pixels: a 1 m object at 1 m depth spans FOCAL_PX pixels. About 309 here."""
FRAMES = 16
DT = 1 / 15
"""Seconds between frames, so a 16-frame clip lasts one second of simulated time."""

DEPTH_SPLITS = ("easy", "size_matched", "cue_conflict")
MOTION_SPLITS = ("easy", "matched_pixel_speed", "looming")
SHAPES = ("sphere", "box", "cylinder")
AZIMUTH_BINS = 8
"""Motion directions: 8 image-plane bins (0 = right, 2 = up, 4 = left, 6 = down) plus "toward" and "away"."""
TOWARD, AWAY = 8, 9


# --- the camera --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Camera:
    """A pinhole camera at `pos` with a pitch (negative looks down) and a yaw (rotation about z)."""

    pos: tuple[float, float, float]
    pitch_deg: float
    yaw_deg: float = 0.0

    @property
    def rotation(self) -> np.ndarray:
        """3 x 3 matrix whose columns are the camera's right, up and back axes in world coordinates."""
        p, y = math.radians(self.pitch_deg), math.radians(self.yaw_deg)
        forward = np.array([math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), math.sin(p)])
        right = np.array([math.cos(y), -math.sin(y), 0.0])
        back = -forward
        up = np.cross(back, right)
        return np.stack([right, up, back], axis=1)

    def to_camera(self, point) -> np.ndarray:
        """World point -> camera frame (x right, y up, z back: a point in front has negative z)."""
        return self.rotation.T @ (np.asarray(point, dtype=float) - np.asarray(self.pos))

    def depth(self, point) -> float:
        """Planar depth of a world point: how far in front of the image plane it is."""
        return float(-self.to_camera(point)[2])

    def project(self, point) -> tuple[float, float]:
        """World point -> continuous pixel (u, v): u counts columns from the left, v rows from the top."""
        x, y, z = self.to_camera(point)
        return float(WIDTH / 2 + FOCAL_PX * x / -z), float(HEIGHT / 2 - FOCAL_PX * y / -z)

    def backproject(self, u: float, v: float, depth: float) -> np.ndarray:
        """Pixel (u, v) at a planar depth -> the world point that lands there."""
        x = (u - WIDTH / 2) * depth / FOCAL_PX
        y = -(v - HEIGHT / 2) * depth / FOCAL_PX
        return np.asarray(self.pos) + self.rotation @ np.array([x, y, -depth])

    def as_dict(self) -> dict:
        return {"pos": [float(c) for c in self.pos], "pitch_deg": float(self.pitch_deg), "yaw_deg": float(self.yaw_deg)}

    def mjcf(self) -> str:
        r = self.rotation
        xyaxes = " ".join(f"{c:.6f}" for c in (*r[:, 0], *r[:, 1]))
        return f'<camera name="cam" pos="{_vec(self.pos)}" xyaxes="{xyaxes}" fovy="{FOVY_DEG}"/>'


# --- MJCF text ---------------------------------------------------------------------------------------------------


def _vec(values) -> str:
    return " ".join(f"{float(v):.6f}" for v in values)


def _geom_size(shape: str, radius: float) -> str:
    """MJCF size for a shape whose 'radius' is its half-width: sphere r; box r r r; cylinder r and half-height r."""
    return {"sphere": f"{radius:.6f}", "box": _vec([radius] * 3), "cylinder": _vec([radius, radius])}[shape]


def build_mjcf(camera: Camera, objects: list[dict], floor_z: float, wall: dict | list[dict] | None = None) -> str:
    """The whole world as MJCF text. Read it: it is short.

    Every object is a mocap body (a body we place by hand each frame, with no physics forces), so the labels are
    exactly the positions we set. The floor is geom 0, objects are geoms 1..n in order, the walls (if any) come last
    ("wall", then "wall2").
    Shadows are off so a hidden object can never give itself away through its shadow, and the floor reflects
    nothing. `<statistic extent="1">` makes the near and far clip planes plain metres (0.05 m and 40 m).
    """
    bodies = []
    for obj in objects:
        yaw = math.radians(obj.get("yaw_deg", 0.0))
        quat = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        bodies.append(
            f'    <body name="{obj["name"]}" mocap="true" pos="{_vec(obj["pos"])}" quat="{_vec(quat)}">\n'
            f'      <geom name="{obj["name"]}" type="{obj["shape"]}" size="{_geom_size(obj["shape"], obj["radius"])}"'
            f' rgba="{_vec(obj["rgba"])}"/>\n'
            f"    </body>"
        )
    walls = [] if wall is None else [wall] if isinstance(wall, dict) else list(wall)
    for k, w in enumerate(walls):
        name = "wall" if k == 0 else f"wall{k + 1}"
        bodies.append(
            f'    <body name="{name}" mocap="true" pos="{_vec(w["pos"])}">\n'
            f'      <geom name="{name}" type="box" size="{_vec(w["half_size"])}" rgba="{_vec(w["rgba"])}"/>\n'
            f"    </body>"
        )
    body_text = "\n".join(bodies)
    return f"""<mujoco model="p19_scene">
  <statistic extent="1" center="0 0 0"/>
  <visual>
    <global offwidth="{WIDTH}" offheight="{HEIGHT}"/>
    <map znear="0.05" zfar="40"/>
    <quality shadowsize="0"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.25 0.25 0.25" specular="0 0 0"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.75 0.82 0.9" rgb2="0.35 0.4 0.48" width="64" height="64"/>
    <texture name="checker" type="2d" builtin="checker" rgb1="0.56 0.56 0.54" rgb2="0.44 0.44 0.42" width="256" height="256"/>
    <material name="floor" texture="checker" texrepeat="20 20" reflectance="0"/>
  </asset>
  <worldbody>
    <light directional="true" dir="0.3 0.6 -1" diffuse="0.55 0.55 0.55" specular="0 0 0" castshadow="false"/>
    <geom name="floor" type="plane" pos="0 0 {floor_z:.6f}" size="40 40 0.1" material="floor"/>
    {camera.mjcf()}
{body_text}
  </worldbody>
</mujoco>
"""


# --- rendering ---------------------------------------------------------------------------------------------------


@dataclass
class Scene:
    """One rendered scene: T frames of RGB, metric depth and segmentation, plus the labels and the MJCF it came from.

    rgb (T, 256, 256, 3) uint8; depth (T, 256, 256) float32 metres; seg (T, 256, 256) int32 geom ids, -1 = sky.
    """

    rgb: np.ndarray
    depth: np.ndarray
    seg: np.ndarray
    labels: dict
    mjcf: str = field(repr=False)

    def digest(self) -> str:
        """md5 over every rendered byte: equal digests mean byte-identical renders."""
        h = hashlib.md5()
        for array in (self.rgb, self.depth, self.seg):
            h.update(np.ascontiguousarray(array).tobytes())
        return h.hexdigest()


def render_frames(mjcf: str, frame_positions: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Render one frame per entry of `frame_positions` ({mocap body name: world position}).

    Returns rgb, depth, seg and {geom name: geom id}. One renderer per world, closed at the end.
    """
    model = mujoco.MjModel.from_xml_string(mjcf)
    data = mujoco.MjData(model)
    mocap_index = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b): model.body_mocapid[b]
                   for b in range(model.nbody) if model.body_mocapid[b] >= 0}
    geom_ids = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g): g for g in range(model.ngeom)}
    rgb, depth, seg = [], [], []
    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    try:
        for positions in frame_positions:
            for name, pos in positions.items():
                data.mocap_pos[mocap_index[name]] = pos
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera="cam")
            rgb.append(renderer.render().copy())
            renderer.enable_depth_rendering()
            renderer.update_scene(data, camera="cam")
            depth.append(renderer.render().copy())
            renderer.disable_depth_rendering()
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera="cam")
            ids = renderer.render()
            renderer.disable_segmentation_rendering()
            # channel 0 is the object id, channel 1 its type; keep geoms only (type mjOBJ_GEOM), everything else -1
            seg.append(np.where(ids[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, ids[..., 0], -1).astype(np.int32))
    finally:
        renderer.close()
    return np.stack(rgb), np.stack(depth).astype(np.float32), np.stack(seg), geom_ids


# --- random draws ------------------------------------------------------------------------------------------------


def _rng(seed: int, family: str, split: str = "") -> np.random.Generator:
    """One private random stream per (seed, family, split): the same seed in another family gives another world."""
    tag = int(hashlib.md5(f"{family}/{split}".encode()).hexdigest()[:8], 16)
    return np.random.default_rng([seed, tag])


def _color(rng) -> tuple[float, float, float, float]:
    """A saturated random colour, so brightness is unrelated to anything geometric."""
    hue = rng.uniform(0, 1)
    sat, val = rng.uniform(0.55, 0.9), rng.uniform(0.55, 0.95)
    i, f = int(hue * 6) % 6, hue * 6 - int(hue * 6)
    p, q, t = val * (1 - sat), val * (1 - f * sat), val * (1 - (1 - f) * sat)
    r, g, b = [(val, t, p), (q, val, p), (p, val, t), (p, q, val), (t, p, val), (val, p, q)][i]
    return (float(r), float(g), float(b), 1.0)


def _random_camera(rng) -> Camera:
    """Control for the 'height in the frame' cue: camera height and pitch change every scene."""
    return Camera(pos=(float(rng.uniform(-0.5, 0.5)), 0.0, float(rng.uniform(0.8, 2.5))),
                  pitch_deg=float(rng.uniform(-25, -5)), yaw_deg=float(rng.uniform(-8, 8)))


FIXED_CAMERA = Camera(pos=(0.0, 0.0, 1.5), pitch_deg=-15.0)
"""The easy split's camera: always the same, so 'higher in the frame' always means 'farther away'."""


def _pixel_reach(shape: str, radius: float, depth: float) -> float:
    """Roughly how many pixels an object's silhouette reaches from its centre (boxes reach further at corners)."""
    return FOCAL_PX * radius / depth * (1.45 if shape == "box" else 1.15 if shape == "cylinder" else 1.0)


# --- family 1: static depth scenes -------------------------------------------------------------------------------


def depth_scene(seed: int, split: str = "cue_conflict", *, n_objects: int = 3,
                randomize_camera: bool | None = None, hidden_supports: bool | None = None) -> Scene:
    """One frame with `n_objects` non-overlapping objects and their exact depths.

    Splits (what each one randomizes):
      easy          fixed camera, objects resting on the floor, one physical size: height in the frame and apparent
                    size both give depth away. This is the split that shows the audit CAN see a cue.
      size_matched  random camera, objects on the floor, physical size proportional to depth so every object covers
                    about the same number of pixels: apparent size is broken, height in the frame is weakened.
      cue_conflict  random camera, size matched, and every object floats on a hidden support at a random image row:
                    neither height in the frame nor apparent size says anything about depth. Half the object pairs
                    have the closer object higher in the frame, which a ground-plane rule gets exactly wrong.

    `randomize_camera` and `hidden_supports` override the split's defaults; the audit's negative control turns both
    off on the cue_conflict split.
    """
    if split not in DEPTH_SPLITS:
        raise ValueError(f"split must be one of {DEPTH_SPLITS}, got {split!r}")
    rng = _rng(seed, "depth", split)
    random_cam = split != "easy" if randomize_camera is None else randomize_camera
    floating = split == "cue_conflict" if hidden_supports is None else hidden_supports
    size_matched = split != "easy"
    camera = _random_camera(rng) if random_cam else FIXED_CAMERA

    objects, pixel_spots = [], []
    attempts = 0
    while len(objects) < n_objects:
        attempts += 1
        if attempts > 5000:
            raise RuntimeError(f"could not place {n_objects} objects (seed {seed}, split {split})")
        shape = SHAPES[rng.integers(len(SHAPES))]
        depth = rng.uniform(2.5, 9.0)
        radius = rng.uniform(16, 24) * depth / FOCAL_PX if size_matched else 0.4
        u = rng.uniform(20, WIDTH - 20)
        if floating:
            v = rng.uniform(20, HEIGHT - 20)
        else:
            # rest on the floor (centre height = radius): solve for the image row that puts the centre there
            r = camera.rotation
            x_c = (u - WIDTH / 2) * depth / FOCAL_PX
            y_c = (radius - camera.pos[2] - r[2, 0] * x_c + r[2, 2] * depth) / r[2, 1]
            v = HEIGHT / 2 - FOCAL_PX * y_c / depth
        reach = _pixel_reach(shape, radius, depth)
        if not (reach + 4 <= u <= WIDTH - reach - 4 and reach + 4 <= v <= HEIGHT - reach - 4):
            continue
        if any(math.hypot(u - pu, v - pv) < reach + pr + 6 for pu, pv, pr in pixel_spots):
            continue  # no overlaps in the main split, so occlusion order is not a cue here
        pixel_spots.append((u, v, reach))
        objects.append({"name": f"obj{len(objects)}", "shape": shape, "radius": float(radius),
                        "rgba": _color(rng), "pos": camera.backproject(u, v, depth),
                        "yaw_deg": float(rng.uniform(0, 90))})

    bottoms = [o["pos"][2] - o["radius"] for o in objects]
    floor_z = 0.0 if not floating else float(min(min(bottoms) - 0.02, camera.pos[2] - 0.5, 0.0))
    mjcf = build_mjcf(camera, objects, floor_z)
    rgb, depth_map, seg, geom_ids = render_frames(mjcf, [{o["name"]: o["pos"] for o in objects}])
    labels = {
        "family": "depth", "seed": seed, "split": split, "random_camera": random_cam, "hidden_supports": floating,
        "camera": camera.as_dict(), "floor_z": floor_z,
        "objects": [{
            "name": o["name"], "geom_id": geom_ids[o["name"]], "shape": o["shape"], "radius": o["radius"],
            "rgba": list(o["rgba"]), "center": [float(c) for c in o["pos"]],
            "depth": camera.depth(o["pos"]), "pixel_center": list(camera.project(o["pos"])),
            "visible_pixels": int((seg[0] == geom_ids[o["name"]]).sum()),
        } for o in objects],
    }
    return Scene(rgb, depth_map, seg, labels, mjcf)


# --- family 2: moving-object clips -------------------------------------------------------------------------------


def _direction_camera_frame(direction_class: int, rng) -> tuple[np.ndarray, float | None]:
    """Unit motion direction in the camera frame, and its image-plane angle (None for toward/away).

    Bins 0-7 are image-plane azimuths 0, 45, ..., 315 degrees (0 = right, 90 = up) with up to 10 degrees of jitter,
    so a bin is a range, not a single angle."""
    if direction_class == TOWARD:
        return np.array([0.0, 0.0, 1.0]), None
    if direction_class == AWAY:
        return np.array([0.0, 0.0, -1.0]), None
    theta = math.radians(45 * direction_class + rng.uniform(-10, 10))
    return np.array([math.cos(theta), math.sin(theta), 0.0]), theta


def motion_clip(seed: int, split: str = "matched_pixel_speed", *, turn_to: int | None = None) -> Scene:
    """16 frames of one ball moving in a straight line with constant acceleration, plus its exact 3D labels.

    Splits:
      easy                 fixed camera, ball at 5 m, any of the 10 directions: pixel speed tracks 3D speed.
      matched_pixel_speed  random camera, image-plane directions only. The 3D speed (0.36-1 m/s) and the pixel
                           travel (36-44 pixels) are drawn independently and the depth (2.5-8.6 m) is set to fit; the
                           radius covers 20-28 pixels. A far fast ball and a near slow ball look the same in pixels
                          .
      looming              toward or away, starting at 3.5-7 m, while its picture position slides 36-44 pixels in a
                           straight line: the only pixel sign of toward vs away is the change in apparent size.
    The ball's start pixel is drawn independently of its direction, so the first frame says nothing about where the
    ball is going.

    `turn_to` (matched_pixel_speed only) builds a counterfactual for a steering test: the same clip for
    frames 0-7, byte for byte, then from frame 7's position the ball keeps the same speed profile but heads
    `turn_to - direction_class` bins (45 degrees each) away from its old heading. Raises ValueError if the turned
    path leaves the picture.
    """
    if split not in MOTION_SPLITS:
        raise ValueError(f"split must be one of {MOTION_SPLITS}, got {split!r}")
    rng = _rng(seed, "motion", split)
    t = np.arange(FRAMES) * DT
    span = t[-1]
    for _ in range(500):
        camera = FIXED_CAMERA if split == "easy" else _random_camera(rng)
        if split == "easy":
            direction_class = int(rng.integers(10))
            depth0, radius = 5.0, 0.4
            speed, accel = rng.uniform(0.2, 0.8), rng.uniform(0.0, 0.4)
        elif split == "matched_pixel_speed":
            direction_class = int(rng.integers(AZIMUTH_BINS))
            # Draw the 3D speed and the pixel travel independently, then put the ball at the depth where that speed
            # covers that many pixels. Every combination lands at 2.5-8.6 m, so nothing is rejected and the two
            # draws stay independent.
            mean_speed, pixels = rng.uniform(0.36, 1.0), rng.uniform(36, 44)
            depth0 = mean_speed * span * FOCAL_PX / pixels
            radius = rng.uniform(20, 28) * depth0 / FOCAL_PX
            travel = mean_speed * span
            accel_share = rng.uniform(0.0, 0.4)
            speed, accel = travel * (1 - accel_share) / span, 2 * travel * accel_share / span**2
        else:  # looming
            direction_class = int(rng.choice([TOWARD, AWAY]))
            depth0 = rng.uniform(3.5, 7.0)
            radius = rng.uniform(20, 28) * depth0 / FOCAL_PX
            speed, accel = rng.uniform(0.3, 0.9), rng.uniform(0.0, 0.3)
            phi = rng.uniform(0, 2 * math.pi)
            pixel_velocity = np.array([math.cos(phi), math.sin(phi)]) * rng.uniform(36, 44) / span  # pixels per second
        direction, theta = _direction_camera_frame(direction_class, rng)
        u0, v0 = rng.uniform(90, 166), rng.uniform(90, 166)
        path = speed * t + 0.5 * accel * t**2
        path_rate = speed + accel * t
        if split == "looming":
            # Move in depth while the picture position slides along a straight line at a fixed pixel speed, so
            # toward and away clips cover the same pixels: only the ball's apparent size tells them apart.
            depths = depth0 - direction[2] * path           # direction z = +1 is toward: depth shrinks
            depth_rate = -direction[2] * path_rate
            uv = np.array([u0, v0]) + np.outer(t, pixel_velocity)
            x = (uv[:, 0] - WIDTH / 2) * depths / FOCAL_PX
            y = -(uv[:, 1] - HEIGHT / 2) * depths / FOCAL_PX
            centers_cam = np.stack([x, y, -depths], axis=1)
            velocity_cam = np.stack([
                (pixel_velocity[0] * depths + (uv[:, 0] - WIDTH / 2) * depth_rate) / FOCAL_PX,
                -(pixel_velocity[1] * depths + (uv[:, 1] - HEIGHT / 2) * depth_rate) / FOCAL_PX,
                -depth_rate], axis=1)
        else:
            start_cam = camera.to_camera(camera.backproject(u0, v0, depth0))
            centers_cam = start_cam + np.outer(path, direction)
            velocity_cam = np.outer(path_rate, direction)
            depths = -centers_cam[:, 2]
        centers = np.asarray(camera.pos) + centers_cam @ camera.rotation.T
        pixels = [camera.project(c) for c in centers]
        reach = [FOCAL_PX * radius / d for d in depths]
        if depths.min() > 2.0 and all(r + 3 <= u <= WIDTH - r - 3 and r + 3 <= v <= HEIGHT - r - 3
                                      for (u, v), r in zip(pixels, reach)):
            break
    else:
        raise RuntimeError(f"no in-frame trajectory found (seed {seed}, split {split})")

    floor_z = float(min(0.0, centers[:, 2].min() - radius - 0.3, camera.pos[2] - 0.5))  # from the untouched path
    turn_frame = FRAMES // 2
    if turn_to is not None:
        if split != "matched_pixel_speed":
            raise ValueError("turn_to needs the matched_pixel_speed split")
        theta = theta + math.radians(45 * (turn_to - direction_class))
        heading = np.array([math.cos(theta), math.sin(theta), 0.0])
        k = turn_frame
        centers_cam = centers_cam.copy()
        centers_cam[k:] = centers_cam[k - 1] + np.outer(path[k:] - path[k - 1], heading)
        velocity_cam = velocity_cam.copy()
        velocity_cam[k:] = np.outer(path_rate[k:], heading)
        depths = -centers_cam[:, 2]
        centers = np.asarray(camera.pos) + centers_cam @ camera.rotation.T
        pixels = [camera.project(c) for c in centers]
        if not all(FOCAL_PX * radius / d + 3 <= u <= WIDTH - FOCAL_PX * radius / d - 3 and
                   FOCAL_PX * radius / d + 3 <= v <= HEIGHT - FOCAL_PX * radius / d - 3
                   for (u, v), d in zip(pixels, depths)):
            raise ValueError(f"the turned path leaves the picture (seed {seed}, turn_to {turn_to})")
    ball = {"name": "ball", "shape": "sphere", "radius": float(radius), "rgba": _color(rng), "pos": centers[0]}
    mjcf = build_mjcf(camera, [ball], floor_z)
    rgb, depth_map, seg, geom_ids = render_frames(mjcf, [{"ball": c} for c in centers])
    labels = {
        "family": "motion", "seed": seed, "split": split, "shuffled": False, "frame_order": list(range(FRAMES)),
        "camera": camera.as_dict(), "floor_z": floor_z, "geom_id": geom_ids["ball"], "radius": float(radius),
        "dt": DT, "direction_class": direction_class, "theta": theta, "speed": float(speed), "accel": float(accel),
        "mean_speed_3d": float(np.linalg.norm(centers[-1] - centers[0]) / span),
        "toward": direction_class == TOWARD, "away": direction_class == AWAY,
        "centers": centers.tolist(), "velocities": (velocity_cam @ camera.rotation.T).tolist(),
        "depths": depths.tolist(), "pixel_centers": [list(p) for p in pixels],
        "visible_pixels": [int((s == geom_ids["ball"]).sum()) for s in seg],
    }
    if turn_to is not None:
        labels.update(turn_to=turn_to, turn_frame=turn_frame)
    return Scene(rgb, depth_map, seg, labels, mjcf)


def shuffle_order(seed: int) -> np.ndarray:
    """The scrambled frame order of `seed`'s shuffled twin: a fixed random permutation, never the identity."""
    rng = np.random.default_rng([seed, 1919])
    order = np.arange(FRAMES)
    while (order == np.arange(FRAMES)).all():
        order = rng.permutation(FRAMES)
    return order


def shuffled_twin(scene: Scene, seed: int) -> Scene:
    """The same 16 frames in a scrambled order (never the original order): every static fact survives, motion
    does not. The control for 'the probe reads appearance, not motion'."""
    order = shuffle_order(seed)
    labels = dict(scene.labels, shuffled=True, frame_order=order.tolist())
    return Scene(scene.rgb[order], scene.depth[order], scene.seg[order], labels, scene.mjcf)


# --- family 3: occluder quadruplets ------------------------------------------------------------------------------

PRESENT, ABSENT = "present", "absent"
QUAD_KEYS = ((PRESENT, PRESENT), (ABSENT, ABSENT), (PRESENT, ABSENT), (ABSENT, PRESENT))
"""(at the start, at the reveal). The first two are possible, the last two impossible."""


def quadruplet(seed: int) -> dict[tuple[str, str], Scene]:
    """Four clips of the same scene: a wall rises in front of a spot on the floor, then lowers again.

    The object is present or absent at the start, crossed with present or absent at the reveal (IntPhys's design,
    Riochet et al. 2018). Any change happens only while the wall hides the spot, so no frame shows an object
    vanishing. Each possible clip shares its start frames with one impossible clip and its end frames with the
    other, so across the pair of possible clips and the pair of impossible clips every frame appears equally often.

    Timeline (random per quadruplet): `a` start frames with the wall down, 2 frames rising, hidden frames up to `b`,
    2 frames lowering, then the reveal until frame 15.
    """
    rng = _rng(seed, "quadruplet")
    camera = Camera(pos=(float(rng.uniform(-0.2, 0.2)), 0.0, float(rng.uniform(1.0, 1.4))),
                    pitch_deg=float(rng.uniform(-12, -6)))
    shape = SHAPES[rng.integers(len(SHAPES))]
    radius = float(rng.uniform(0.2, 0.3))
    obj_pos = np.array([rng.uniform(-0.6, 0.6), rng.uniform(4.0, 5.5), radius])
    half = np.array([1.0, 0.05, 0.9])
    wall_x, wall_y = obj_pos[0] + rng.uniform(-0.2, 0.2), obj_pos[1] - rng.uniform(1.2, 2.0)
    wall_up, wall_down = half[2], -half[2] - 0.05
    a, b = int(rng.integers(2, 4)), int(rng.integers(9, 12))
    heights = []
    for f in range(FRAMES):
        if f < a or f >= b + 2:
            heights.append(wall_down)
        elif f < a + 2:
            heights.append(wall_down + (wall_up - wall_down) * (f - a + 1) / 3)
        elif f < b:
            heights.append(wall_up)
        else:
            heights.append(wall_down + (wall_up - wall_down) * (b + 2 - f) / 3)
    obj = {"name": "obj0", "shape": shape, "radius": radius, "rgba": _color(rng), "pos": obj_pos,
           "yaw_deg": float(rng.uniform(0, 90))}
    wall = {"pos": np.array([wall_x, wall_y, wall_down]), "half_size": half, "rgba": _color(rng)}
    away = np.asarray(camera.pos) + np.array([0.0, -30.0, 0.0])  # behind the camera: out of the picture entirely
    mjcf = build_mjcf(camera, [obj], 0.0, wall)
    switch_frame = (a + 2 + b) // 2

    clips = {}
    for start, end in QUAD_KEYS:
        present = [(start if f < switch_frame else end) == PRESENT for f in range(FRAMES)]
        frames = [{"obj0": obj_pos if present[f] else away, "wall": np.array([wall_x, wall_y, heights[f]])}
                  for f in range(FRAMES)]
        rgb, depth_map, seg, geom_ids = render_frames(mjcf, frames)
        labels = {
            "family": "quadruplet", "seed": seed, "start": start, "end": end, "possible": start == end,
            "camera": camera.as_dict(), "shape": shape, "radius": radius, "object_center": obj_pos.tolist(),
            "geom_id": geom_ids["obj0"], "wall_geom_id": geom_ids["wall"],
            "phases": {"start_end": a, "rise_end": a + 2, "hidden_end": b, "lower_end": b + 2},
            "switch_frame": switch_frame, "present": present, "wall_z": [float(h) for h in heights],
            "visible_pixels": [int((s == geom_ids["obj0"]).sum()) for s in seg],
        }
        clips[(start, end)] = Scene(rgb, depth_map, seg, labels, mjcf)
    return clips


def continuity_quadruplet(seed: int) -> dict[tuple[str, str], Scene]:
    """Four clips of a ball rolling sideways behind two walls with a gap between them (a second family).

    Every clip starts with the ball hidden behind the first wall. The first factor is whether a ball crosses the gap;
    the second is whether a ball comes out from behind the second wall. The switch happens while the ball is fully
    hidden behind the second wall, so, as in `quadruplet`, every frame appears once in a possible clip and once in an
    impossible one:
        (present, present)  the ball crosses the gap and comes out              possible
        (absent, absent)    two walls, nothing moves                             possible
        (present, absent)   the ball crosses the gap, goes behind wall 2, never comes out   impossible
        (absent, present)   nothing in the gap, yet a ball comes out of wall 2  impossible (it skipped the gap)
    Labels use the same keys as `quadruplet` ("start" = before the switch, "end" = after).

    The layout is drawn in pixels (ball radius 15-18 px, 13-15 px per frame, 3 m/s or so at 4-5 m) and turned into
    metres, then checked against the segmentation: hidden at frame 0 and at the switch, fully visible in the gap and
    at the end ("fully" = at least 90% of its largest area, which perspective changes across the picture). Draws
    that fail the check are redrawn.
    """
    rng = _rng(seed, "continuity")
    for _ in range(200):
        camera = Camera(pos=(float(rng.uniform(-0.2, 0.2)), 0.0, float(rng.uniform(1.0, 1.3))),
                        pitch_deg=float(rng.uniform(-10, -6)))
        depth_b = float(rng.uniform(4.0, 5.0))
        rho, sigma = float(rng.uniform(15, 18)), float(rng.uniform(13, 15))
        gap_w, wall2_w = 2 * rho + sigma * rng.uniform(1.6, 2.2), 2 * rho + sigma * rng.uniform(1.6, 2.2)
        left_to_right = bool(rng.integers(2))
        # Pixel layout along the direction of travel, measured from the inner edge of wall 1.
        b = float(rng.uniform(52, 60))
        x0 = b - rho - sigma * rng.uniform(1.0, 1.4)                  # frame 0: hidden behind wall 1
        cols = x0 + sigma * np.arange(FRAMES)
        edges = {"w1": (-20.0, b), "w2": (b + gap_w, b + gap_w + wall2_w)}
        if not left_to_right:
            cols, edges = WIDTH - cols, {k: (WIDTH - e[1], WIDTH - e[0]) for k, e in edges.items()}
        radius = rho * depth_b / FOCAL_PX
        # Put the ball on the floor at its depth; its image row follows from the camera.
        r = camera.rotation
        y_c = (radius - camera.pos[2] + r[2, 2] * depth_b) / r[2, 1]
        row = HEIGHT / 2 - FOCAL_PX * y_c / depth_b
        centers = np.array([camera.backproject(c, row, depth_b) for c in cols])
        centers[:, 2] = radius
        depth_w = depth_b - float(rng.uniform(1.0, 1.5))
        walls = []
        for key in ("w1", "w2"):
            lo, hi = (camera.backproject(e, row, depth_w) for e in edges[key])
            center = (lo + hi) / 2
            walls.append({"pos": np.array([center[0], center[1], 0.55]),
                          "half_size": np.array([abs(hi[0] - lo[0]) / 2, 0.05, 0.55]), "rgba": _color(rng)})
        ball = {"name": "obj0", "shape": "sphere", "radius": radius, "rgba": _color(rng), "pos": centers[0]}
        mjcf = build_mjcf(camera, [ball], 0.0, walls)
        _, _, seg, ids = render_frames(mjcf, [{"obj0": c} for c in centers])
        visible = [int((s == ids["obj0"]).sum()) for s in seg]
        full = max(visible)
        hidden2 = [f for f in range(FRAMES) if visible[f] == 0 and any(visible[g] >= 0.9 * full for g in range(f))]
        gap_frames = [f for f in range(FRAMES) if visible[f] >= 0.9 * full and (not hidden2 or f < hidden2[0])]
        if visible[0] == 0 and gap_frames and hidden2 and visible[-1] >= 0.9 * full and \
                hidden2[0] <= FRAMES // 2 + 2 and FRAMES // 2 - 1 <= hidden2[-1]:
            break
    else:
        raise RuntimeError(f"no continuity layout found (seed {seed})")
    switch_frame = hidden2[len(hidden2) // 2]
    away = np.asarray(camera.pos) + np.array([0.0, -30.0, 0.0])
    clips = {}
    for start, end in QUAD_KEYS:
        present = [(start if f < switch_frame else end) == PRESENT for f in range(FRAMES)]
        rgb, depth_map, seg, geom_ids = render_frames(mjcf, [{"obj0": centers[f] if present[f] else away}
                                                             for f in range(FRAMES)])
        labels = {
            "family": "continuity", "seed": seed, "start": start, "end": end, "possible": start == end,
            "camera": camera.as_dict(), "shape": "sphere", "radius": radius, "centers": centers.tolist(),
            "geom_id": geom_ids["obj0"], "wall_geom_ids": [geom_ids["wall"], geom_ids["wall2"]],
            "left_to_right": left_to_right, "gap_frames": gap_frames, "hidden_behind_wall2": hidden2,
            "switch_frame": switch_frame, "present": present,
            "visible_pixels": [int((s == geom_ids["obj0"]).sum()) for s in seg],
        }
        clips[(start, end)] = Scene(rgb, depth_map, seg, labels, mjcf)
    return clips

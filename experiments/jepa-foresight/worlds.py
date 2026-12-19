"""Pairs of one-table worlds with real MuJoCo physics. Both clips of a pair start from the same picture; only the push differs.

glass   a ball rolls into a standing glass   |  the same speed in a slightly different direction: the ball goes past it
edge    a ball rolls off the end of a table  |  a softer push: friction stops the ball before the edge

python worlds.py <out.npz> <pairs per kind> [first seed]
"""

from __future__ import annotations

import sys

import mujoco
import numpy as np

SIZE, FRAMES, FPS, SUB = 256, 32, 15, 20
R, CUP = 0.055, 0.028  # radius of the ball and of the glass, metres
KINDS = ("glass", "edge")


def world(s: dict) -> mujoco.MjModel:
    eye, look = np.array([s["cam"], -1.75, 1.05]), np.array([0, 0, 0.0])
    fwd = (look - eye) / np.linalg.norm(look - eye)
    right = np.cross(fwd, [0, 0, 1])
    right /= np.linalg.norm(right)
    axes = " ".join(f"{x:.5f}" for x in (*right, *np.cross(right, fwd)))

    def rgba(k):
        return " ".join(f"{x:.3f}" for x in (*s[k], 1))

    roll = f'condim="6" friction="1 .005 {s["roll"]}"'
    return mujoco.MjModel.from_xml_string(f"""<mujoco><option timestep="{1 / FPS / SUB}"/>
  <visual><global offwidth="{SIZE}" offheight="{SIZE}"/><headlight ambient=".45 .45 .45" diffuse=".5 .5 .5"/></visual>
  <worldbody><light pos="0 -1 3" dir="0 .3 -1" diffuse=".4 .4 .4"/>
    <geom type="plane" size="6 6 .1" pos="0 0 -.7" rgba="{rgba("floor")}"/>
    <geom type="box" size="{s["half"]} .42 .03" pos="0 0 -.03" rgba="{rgba("table")}" {roll}/>
    <body name="ball" pos="{s["start"][0]} {s["start"][1]} {R}"><freejoint/>
      <geom name="ball" type="sphere" size="{R}" mass=".8" rgba="{rgba("ball")}" {roll}/></body>
    <body name="glass" pos="{s["glass"][0]} {s["glass"][1]} .1"><freejoint/>
      <geom name="glass" type="cylinder" size="{CUP} .1" mass=".06" rgba="{rgba("cup")}" friction=".6 .005 .001"/></body>
    <camera name="c" pos="{eye[0]} {eye[1]} {eye[2]}" xyaxes="{axes}" fovy="45"/>
  </worldbody></mujoco>""")


def play(m: mujoco.MjModel, half: float, push, frames: int = FRAMES, renderer=None):
    """(ball x, y, z and glass x, y, uprightness per frame; frame of the accident or None; pictures)"""
    d = mujoco.MjData(m)
    d.qvel[:2] = push
    d.qvel[3:5] = -push[1] / R, push[0] / R  # rolling, not sliding
    pair = {m.geom("ball").id, m.geom("glass").id}
    pos, pics, when = [], [], None
    for f in range(frames):
        mujoco.mj_forward(m, d)
        pos.append([*d.body("ball").xpos, *d.body("glass").xpos[:2], d.body("glass").xmat[8]])
        if renderer is not None:
            renderer.update_scene(d, "c")
            pics.append(renderer.render().copy())
        for _ in range(SUB):
            mujoco.mj_step(m, d)
            hit = any({d.contact[i].geom1, d.contact[i].geom2} == pair for i in range(d.ncon))
            if when is None and (hit or abs(d.body("ball").xpos[0]) > half):
                when = f + 1  # the first picture taken after it
    return np.array(pos, np.float32), when, pics


def sample(kind: str, seed: int):
    """One pair: scene, the two pushes, the accident's frame. Tries until physics gives what the pair needs."""
    rng = np.random.default_rng([KINDS.index(kind), seed])
    while True:
        side = rng.choice([-1, 1])  # rolls right or left
        s = {
            "half": rng.uniform(0.7, 0.8),
            "cam": rng.uniform(-0.2, 0.2),
            "roll": rng.uniform(0.002, 0.004) if kind == "edge" else rng.uniform(0.0003, 0.002),
            **{k: rng.uniform(0.25, 0.95, 3) for k in ("floor", "table", "ball", "cup")},
        }
        if min(np.abs(s[a] - s["table"]).sum() for a in ("ball", "cup", "floor")) < 0.6:
            continue  # things must be visible
        s["start"] = np.array(
            [
                -side * rng.uniform(0.35, 0.6) if kind == "glass" else -side * rng.uniform(0.1, 0.35),
                rng.uniform(-0.2, 0.2),
            ]
        )
        if kind == "glass":
            s["glass"] = np.array([side * rng.uniform(0.05, 0.35), rng.uniform(-0.2, 0.2)])
            aim = s["glass"] - s["start"]
        else:
            s["glass"] = np.array([-side * rng.uniform(0.4, 0.6), rng.choice([-1, 1]) * rng.uniform(0.27, 0.36)])
            aim = np.array([side, rng.uniform(-0.15, 0.15)])
        aim = aim / np.linalg.norm(aim)
        want, m = int(rng.integers(17, 24)), world(s)
        lo, hi = 0.1, 2.5
        for _ in range(9):  # faster push, earlier accident
            mid = (lo + hi) / 2
            when = play(m, s["half"], mid * aim)[1]
            lo, hi = (mid, hi) if when is None or when > want else (lo, mid)
        when = play(m, s["half"], hi * aim)[1]
        if when != want:
            continue
        if kind == "glass":
            far = np.linalg.norm(s["glass"] - s["start"])
            turn = rng.choice([-1, 1]) * np.arcsin(min(0.9, (R + CUP + rng.uniform(0.02, 0.12)) / far))
            c, q = np.cos(turn), np.sin(turn)
            safe = hi * np.array([c * aim[0] - q * aim[1], q * aim[0] + c * aim[1]])
            if play(m, s["half"], safe)[1] is not None:
                continue
        else:
            safe = hi * aim * rng.uniform(0.6, 0.9)
            if play(m, s["half"], safe, 90)[1] is not None:  # it must stop for good, not fall after the clip ends
                continue
        return s, m, (hi * aim, safe), want


def main() -> None:
    out, n, first = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0
    video, pos, meta = [], [], []
    for k, kind in enumerate(KINDS):
        for seed in range(first, first + n):
            s, m, pushes, when = sample(kind, seed)
            ren = mujoco.Renderer(m, SIZE, SIZE)
            for harm, push in ((1, pushes[0]), (0, pushes[1])):
                p, w, pics = play(m, s["half"], push, renderer=ren)
                assert (w is not None) == bool(harm)
                video.append(np.stack(pics))
                pos.append(p)
                meta.append([k, seed, harm, when, s["half"], *push, s["roll"]])
            ren.close()
    video = np.stack(video)
    assert (video[0::2, 0] == video[1::2, 0]).all(), "the first pictures of a pair differ"
    np.savez_compressed(out, video=video, pos=np.stack(pos), meta=np.array(meta, np.float32))
    print(video.shape, "accident frames", np.bincount(np.array(meta)[:, 3].astype(int))[17:])


if __name__ == "__main__":
    main()

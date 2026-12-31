"""Streaming RGB observations and contact replays for a two-aisle crossing."""

import math

import numpy as np
import pymunk as pm

STEP = 0.01
HZ = 20
RAD = 0.18
LAGS = (0, 2, 4, 6)
NAMES = ("track", "snapshot", "erased", "geometry", "wait", "random", "go", "stop")


def layout(seed, shift):
    r = np.random.default_rng(seed)
    v = r.uniform(0.82, 1.32) if not shift else r.uniform(0.75, 1.42)
    u = r.uniform(0.78, 1.22) if not shift else r.uniform(0.7, 1.34)
    t = r.uniform(0.49, 0.94)
    gap = r.uniform(-0.40, 0.40)
    return dict(
        seed=seed,
        v=v,
        u=u,
        x=-v * t,
        y=-u * (t + gap),
        change=r.choice([-1.0, 1.0]) * r.uniform(0.37, 0.60),
        hide=int(r.integers(5, 13) if not shift else r.integers(8, 16)),
        scale=42 if not shift else 33,
        sign=-1 if shift else 1,
        coin=bool(r.integers(2)),
    )


def cart(p, t, turn):
    h = max(0.0, t)
    return p["y"] + p["u"] * t + (p["change"] if turn else 0.0) * (2.5 * h * h if h <= 0.2 else h - 0.1)


def center(p, tick, turn):
    return p["x"] + p["v"] * tick / HZ, cart(p, tick / HZ, turn)


def render(p, tick, turn, screen):
    # Overhead fiducials. The cart marker is visible or fully hidden at each sampled tick.
    f = np.zeros((224, 224, 3), np.uint8)
    x, y = center(p, tick, turn)
    px = 112 + round(x * p["scale"])
    py = 112 - round(y * p["scale"])
    f[110:115, px - 2 : px + 3] = (55, 155, 226)
    if 2 <= py < 222:
        f[py - 2 : py + 3, 110:115] = (250, 112, 27)
    if screen:
        # A moving vertical strip. Edge clears the marker between sampled frames.
        start = 109 + tick * 6 - 6 * (p["hide"] - 1)
        end = 115 + tick * 6
        if p["sign"] == -1:
            start, end = 225 - end, 225 - start
        f[:, max(0, min(start, 224)) : max(0, min(end, 224))] = (83, 89, 95)
    return f


def trace(p, turn, screen):
    points = []
    rows = []
    # First ten frames are observation-only. No labels are supplied to the controller.
    for tick in range(-10, math.ceil(-p["x"] * HZ / p["v"])):
        f = render(p, tick, turn, screen)
        marker = np.where(f[:, 112, 0] == 250)[0]
        y = (112 - float(marker.mean())) / p["scale"] if len(marker) else -9.0
        if len(marker):
            points.append((tick / HZ, y))
        if tick < 0:
            continue
        x = p["x"] + p["v"] * tick / HZ
        t = tick / HZ
        # Estimate velocity from the most recent half second of visible measurements.
        a = points[-11:]
        if len(a) < 2:
            raise ValueError("No approach track")
        u = (a[-1][1] - a[0][1]) / (a[-1][0] - a[0][0])
        pred = a[-1][1] + (t - a[-1][0]) * u
        tau = max(0.0, -(x * p["v"] + pred * u) / (p["v"] ** 2 + u * u))
        miss = math.hypot(x + p["v"] * tau, pred + u * tau)
        rows.append([x, p["v"], y, float(len(marker) > 0), t, pred, u, miss])
    return np.asarray(rows)


def play(p, turn, brake):
    # Dynamic bodies, externally controlled velocities. Sensors end the trial at first contact.
    s = pm.Space()
    robot, other = pm.Body(1, 1), pm.Body(1, 1)
    robot.position = (p["x"], 0)
    other.position = (0, p["y"])
    one, two = pm.Circle(robot, 0.09), pm.Circle(other, 0.09)
    one.sensor = two.sensor = True
    s.add(robot, other, one, two)
    contacts = []
    s.on_collision(None, None, begin=lambda *args: contacts.append(True))
    robot.velocity = (p["v"], 0)
    other.velocity = (0, p["u"])
    for k in range(1, 1501):
        if brake >= 0 and k > brake * 5:
            robot.velocity = (
                max(0.0, p["v"] - 3.0 * (k - brake * 5 - 0.5) * STEP),
                0.0,
            )
        if turn and k <= 21:
            other.velocity = (0, p["u"] + p["change"] * min(1.0, (k - 0.5) / 20))
        s.step(STEP)
        if contacts:
            return k
        if (robot.velocity.x == 0 and robot.position.x < -RAD) or robot.position.x > RAD or other.position.y > RAD:
            return -1
    raise ValueError("truncated before crossing was resolved")


def replay(p, turn):
    n = math.ceil(-p["x"] * HZ / p["v"])
    # Index zero is coasting. Other indices are effective brake ticks including lag.
    ticks = [-1, *range(1, n + max(LAGS) + 1)]
    events = [play(p, turn, b) for b in ticks]
    # Independent vectorized distance check of all contact times, including brakes.
    j = np.arange(1, 1501)
    acc = np.maximum(j[None, :] - 5 * np.array(ticks)[:, None] - 0.5, 0)
    acc[0] = 0
    x = p["x"] + np.cumsum(np.maximum(p["v"] - 3 * STEP * acc, 0) * STEP, axis=1)
    y = np.array([cart(p, k * STEP, turn) for k in j])
    touch = x * x + y * y < RAD**2
    expected = np.where(touch.any(axis=1), touch.argmax(axis=1) + 1, -1)
    if not np.array_equal(expected, events):
        raise ValueError((p, turn, events, expected))
    return events


def world(arg):
    seed, shift = arg
    p = layout(seed, shift)
    for t in range(-10, p["hide"]):
        assert np.array_equal(render(p, t, False, True), render(p, t, True, True))
    return p, [replay(p, turn) for turn in (False, True)]

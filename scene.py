"""Conference hall: static room, instanced seats and audience, a walking speaker, slides."""

from __future__ import annotations

import math
import random

import numpy as np

from slides import make_slide

STAGE_H = 0.62
SCREEN = {
    "cx": 0.0,
    "cy": 3.25,
    "z": 0.48,
    "w": 6.4,
    "h": 3.6,
}

_SHIRT_COLORS = (
    (0.78, 0.24, 0.20),
    (0.16, 0.36, 0.74),
    (0.14, 0.48, 0.34),
    (0.86, 0.74, 0.28),
    (0.48, 0.24, 0.58),
    (0.90, 0.90, 0.93),
    (0.18, 0.20, 0.24),
    (0.86, 0.46, 0.18),
    (0.20, 0.55, 0.62),
    (0.62, 0.28, 0.32),
)


def _quad(corners: tuple, color: tuple[float, float, float], part: float) -> list[tuple]:
    p0, p1, p2, p3 = (np.array(p, dtype=np.float64) for p in corners)
    normal = np.cross(p1 - p0, p3 - p0)
    length = np.linalg.norm(normal)
    if length < 1e-8:
        normal = np.array([0.0, 1.0, 0.0])
    else:
        normal = normal / length
    rows = []
    for point in (p0, p1, p2, p0, p2, p3):
        rows.append((*point, *normal, *color, part))
    return rows


def box(center, size, color, part: float = 0.0) -> list[tuple]:
    cx, cy, cz = center
    hx, hy, hz = size[0] / 2, size[1] / 2, size[2] / 2
    x0, x1 = cx - hx, cx + hx
    y0, y1 = cy - hy, cy + hy
    z0, z1 = cz - hz, cz + hz
    faces = (
        ((x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)),
        ((x0, y0, z1), (x1, y0, z1), (x1, y0, z0), (x0, y0, z0)),
        ((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)),
        ((x0, y0, z1), (x0, y1, z1), (x0, y1, z0), (x0, y0, z0)),
        ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)),
        ((x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0)),
    )
    rows: list[tuple] = []
    for face in faces:
        rows.extend(_quad(face, color, part))
    return rows


def mesh_from(parts: list) -> np.ndarray:
    rows: list[tuple] = []
    for center, size, color, part in parts:
        rows.extend(box(center, size, color, part))
    return np.asarray(rows, dtype=np.float32)


def _screen_quad() -> np.ndarray:
    w = SCREEN["w"]
    h = SCREEN["h"]
    z = SCREEN["z"]
    x0 = SCREEN["cx"] - w / 2
    x1 = SCREEN["cx"] + w / 2
    y0 = SCREEN["cy"] - h / 2
    y1 = SCREEN["cy"] + h / 2
    # Two triangles, UV origin at the bottom so it matches the flipped slide texture.
    corners = (
        (x0, y0, z, 0.0, 0.0),
        (x1, y0, z, 1.0, 0.0),
        (x1, y1, z, 1.0, 1.0),
        (x0, y0, z, 0.0, 0.0),
        (x1, y1, z, 1.0, 1.0),
        (x0, y1, z, 0.0, 1.0),
    )
    return np.asarray(corners, dtype=np.float32)


def _hall_mesh() -> np.ndarray:
    wood = (0.45, 0.30, 0.16)
    wood_dark = (0.28, 0.18, 0.10)
    wall = (0.62, 0.60, 0.56)
    wall_dark = (0.40, 0.38, 0.36)
    carpet = (0.22, 0.20, 0.26)
    runner = (0.30, 0.16, 0.18)
    curtain = (0.38, 0.08, 0.12)
    bezel = (0.05, 0.05, 0.06)
    parts = [
        ((0, -0.05, 12), (18, 0.1, 24), carpet, 0),
        ((0, 0.01, 14), (1.6, 0.02, 16), runner, 0),
        ((0, STAGE_H / 2, 3.1), (14.5, STAGE_H, 5.6), wood, 0),
        ((0, 0.22, 6.35), (14.5, 0.22, 0.7), wood_dark, 0),
        ((0, 0.42, 6.9), (10.0, 0.16, 0.45), wood_dark, 0),
        ((-9.05, 3.0, 12), (0.12, 6.0, 24), wall, 0),
        ((9.05, 3.0, 12), (0.12, 6.0, 24), wall, 0),
        ((0, 3.0, -0.15), (18.2, 6.0, 0.16), wall_dark, 0),
        ((0, 3.0, 23.6), (18.2, 6.0, 0.16), wall, 0),
        ((0, 6.02, 12), (18.2, 0.08, 24), (0.72, 0.71, 0.68), 0),
        ((-4.2, 3.3, 0.30), (1.3, 4.4, 0.18), curtain, 0),
        ((4.2, 3.3, 0.30), (1.3, 4.4, 0.18), curtain, 0),
        (
            (SCREEN["cx"], SCREEN["cy"], SCREEN["z"] - 0.08),
            (SCREEN["w"] + 0.28, SCREEN["h"] + 0.28, 0.08),
            bezel,
            0,
        ),
        ((-3.5, STAGE_H + 0.55, 4.3), (0.7, 1.1, 0.45), (0.16, 0.17, 0.20), 0),
    ]
    return mesh_from(parts)


def _seated_mesh() -> np.ndarray:
    skin = (0.86, 0.70, 0.56)
    pants = (0.10, 0.11, 0.14)
    hair = (0.12, 0.09, 0.08)
    return mesh_from(
        [
            ((0, 0.40, 0.06), (0.46, 0.16, 0.38), pants, 0),
            ((0, 0.82, 0.0), (0.36, 0.46, 0.22), (1, 1, 1), 1),
            ((-0.26, 0.78, 0.02), (0.10, 0.34, 0.12), (1, 1, 1), 1),
            ((0.26, 0.78, 0.02), (0.10, 0.34, 0.12), (1, 1, 1), 1),
            ((0, 1.24, 0.0), (0.20, 0.22, 0.20), skin, 2),
            ((0, 1.24, -0.12), (0.05, 0.045, 0.05), skin, 2),
            ((0, 1.36, -0.01), (0.21, 0.08, 0.21), hair, 2),
        ]
    )


def _chair_mesh() -> np.ndarray:
    cloth = (0.13, 0.16, 0.28)
    return mesh_from(
        [
            ((0, 0.28, 0.02), (0.50, 0.07, 0.48), cloth, 0),
            ((0, 0.62, -0.20), (0.50, 0.58, 0.07), cloth, 0),
        ]
    )


def _standing_mesh() -> np.ndarray:
    skin = (0.80, 0.64, 0.50)
    pants = (0.08, 0.08, 0.10)
    hair = (0.08, 0.07, 0.07)
    return mesh_from(
        [
            ((0, 0.48, 0.0), (0.30, 0.96, 0.22), pants, 0),
            ((0, 1.22, 0.0), (0.42, 0.56, 0.24), (1, 1, 1), 1),
            ((-0.30, 1.16, 0.0), (0.10, 0.50, 0.12), (1, 1, 1), 1),
            ((0.30, 1.16, 0.0), (0.10, 0.50, 0.12), (1, 1, 1), 1),
            ((0, 1.68, 0.0), (0.20, 0.22, 0.20), skin, 2),
            ((0, 1.68, -0.12), (0.05, 0.05, 0.05), skin, 2),
            ((0, 1.80, -0.01), (0.21, 0.09, 0.21), hair, 2),
        ]
    )


def _seat_positions() -> list[tuple[float, float, float]]:
    seats = []
    for row in range(8):
        z = 8.2 + row * 1.18
        for side in (-1, 1):
            for col in range(6):
                x = side * (0.95 + col * 0.74)
                seats.append((x, 0.0, z))
    return seats


def ray_aabb(origin, direction, bmin, bmax) -> float | None:
    tmin = 0.0
    tmax = 1e9
    for axis in range(3):
        if abs(direction[axis]) < 1e-8:
            if origin[axis] < bmin[axis] or origin[axis] > bmax[axis]:
                return None
            continue
        inv = 1.0 / direction[axis]
        t1 = (bmin[axis] - origin[axis]) * inv
        t2 = (bmax[axis] - origin[axis]) * inv
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return None
    if tmax < 0:
        return None
    return tmin if tmin >= 0 else tmax


class HallScene:
    def __init__(self, rng: random.Random | None = None) -> None:
        self.rng = rng or random.Random()
        self.hall = _hall_mesh()
        self.seated = _seated_mesh()
        self.standing = _standing_mesh()
        self.chair = _chair_mesh()
        self.screen = _screen_quad()
        seats = _seat_positions()
        self.people = np.zeros((len(seats), 8), dtype=np.float32)
        self.chairs = np.zeros((len(seats), 8), dtype=np.float32)
        self._head_target = np.zeros(len(seats), dtype=np.float32)
        self._head_timer = np.array(
            [self.rng.uniform(0.3, 2.2) for _ in seats], dtype=np.float32
        )
        for index, (x, y, z) in enumerate(seats):
            color = _SHIRT_COLORS[index % len(_SHIRT_COLORS)]
            self.people[index, 0:3] = (x, y + self.rng.uniform(-0.02, 0.04), z)
            self.people[index, 3:6] = color
            self.people[index, 6] = self.rng.uniform(0, math.tau)
            self.chairs[index, 0:3] = (x, y, z)
            self.chairs[index, 3:6] = (1, 1, 1)
        self.speaker = np.zeros((1, 8), dtype=np.float32)
        self.speaker[0, 3:6] = (0.10, 0.11, 0.14)
        self.speaker_pos = np.array([0.0, STAGE_H, 3.6], dtype=np.float32)
        self.speaker_yaw = math.pi
        self._waypoints = [
            np.array([-2.6, 4.5], dtype=np.float32),
            np.array([0.3, 4.7], dtype=np.float32),
            np.array([2.5, 4.2], dtype=np.float32),
            np.array([1.4, 2.5], dtype=np.float32),
            np.array([-1.6, 2.3], dtype=np.float32),
            np.array([0.0, 3.3], dtype=np.float32),
            np.array([-3.1, 3.4], dtype=np.float32),
            np.array([2.1, 3.1], dtype=np.float32),
        ]
        self._goal = 0
        self._pause = self.rng.uniform(1.2, 2.5)
        self.slide = make_slide(self.rng)
        self.slide_dirty = True
        self._slide_interval = self.rng.uniform(8.0, 12.0)
        self._slide_t = 0.0
        self._sync_speaker()

    def update(self, dt: float) -> None:
        self._move_speaker(dt)
        self._sway_heads(dt)
        self._slide_t += dt
        if self._slide_t >= self._slide_interval:
            self._slide_t = 0.0
            self._slide_interval = self.rng.uniform(8.0, 12.0)
            self.slide = make_slide(self.rng)
            self.slide_dirty = True

    def _move_speaker(self, dt: float) -> None:
        if self._pause > 0:
            self._pause -= dt
            goal_yaw = math.pi
        else:
            goal = self._waypoints[self._goal]
            delta = goal - self.speaker_pos[[0, 2]]
            dist = float(np.linalg.norm(delta))
            if dist < 0.08:
                choices = [i for i in range(len(self._waypoints)) if i != self._goal]
                self._goal = self.rng.choice(choices)
                self._pause = self.rng.uniform(2.0, 6.0)
                goal_yaw = math.pi
            else:
                step = min(0.9 * dt, dist)
                self.speaker_pos[0] += float(delta[0] / dist) * step
                self.speaker_pos[2] += float(delta[1] / dist) * step
                goal_yaw = math.atan2(-float(delta[0]), -float(delta[1]))
        diff = (goal_yaw - self.speaker_yaw + math.pi) % math.tau - math.pi
        self.speaker_yaw += diff * min(1.0, dt * 3.0)
        self._sync_speaker()

    def _sync_speaker(self) -> None:
        self.speaker[0, 0:3] = self.speaker_pos
        self.speaker[0, 7] = self.speaker_yaw

    def _sway_heads(self, dt: float) -> None:
        self._head_timer -= dt
        ready = np.flatnonzero(self._head_timer <= 0)
        if ready.size > 3:
            ready = ready[:3]
        for index in ready:
            self._head_target[index] = self.rng.uniform(-0.4, 0.4)
            self._head_timer[index] = self.rng.uniform(0.8, 3.2)
        yaw = self.people[:, 7]
        yaw += (self._head_target - yaw) * min(1.0, dt * 2.5)
        self.people[:, 7] = yaw

    def focus_distance(self, origin, direction) -> float:
        best = 28.0
        px, py, pz = (float(self.speaker_pos[0]), float(self.speaker_pos[1]), float(self.speaker_pos[2]))
        boxes = (
            ((px - 0.35, py, pz - 0.35), (px + 0.35, py + 1.9, pz + 0.35)),
            (
                (SCREEN["cx"] - SCREEN["w"] / 2, SCREEN["cy"] - SCREEN["h"] / 2, SCREEN["z"] - 0.2),
                (SCREEN["cx"] + SCREEN["w"] / 2, SCREEN["cy"] + SCREEN["h"] / 2, SCREEN["z"] + 0.2),
            ),
            ((-7.2, STAGE_H, 0.6), (7.2, STAGE_H + 1.4, 5.6)),
            ((-6.2, 0.3, 7.6), (6.2, 1.6, 17.2)),
            ((-9.0, 0.0, -0.2), (9.0, 0.2, 23.0)),
        )
        for bmin, bmax in boxes:
            hit = ray_aabb(origin, direction, bmin, bmax)
            if hit is not None and 0.2 < hit < best:
                best = hit
        return best

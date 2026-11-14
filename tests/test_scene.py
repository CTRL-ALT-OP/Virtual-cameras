"""Hall motion that does not need a GPU."""

from __future__ import annotations

import random

import numpy as np

from scene import HallScene
from slides import SLIDE_H, SLIDE_W, make_slide


def test_slide_buffer_is_a_single_texture():
    slide = make_slide(random.Random(0))
    assert len(slide) == SLIDE_W * SLIDE_H * 3


def test_speaker_leaves_the_podium_and_slides_change():
    scene = HallScene(random.Random(2))
    start = scene.speaker_pos.copy()
    first_slide = scene.slide
    for _ in range(400):
        scene.update(0.05)
    assert not np.allclose(scene.speaker_pos, start)
    assert scene.slide != first_slide
    assert len(scene.people) == 96


def test_focus_ray_hits_something_in_front_of_the_camera():
    scene = HallScene(random.Random(0))
    origin = np.array([0.0, 4.6, 20.5], dtype=np.float32)
    direction = np.array([0.0, -0.15, -1.0], dtype=np.float32)
    direction /= np.linalg.norm(direction)
    distance = scene.focus_distance(origin, direction)
    assert 2.0 < distance < 28.0

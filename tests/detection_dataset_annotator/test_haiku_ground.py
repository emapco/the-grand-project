"""The Haiku review's classical water hint (tools/detection_dataset_annotator/haiku_ground.py)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from tools.detection_dataset_annotator import haiku_ground


def _bgr(h: int, s: int, v: int) -> tuple[int, ...]:
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])


GRASS = _bgr(50, 150, 80)
SHADED_WATER = _bgr(95, 160, 40)  # darker than the ground classes' water: they take it for forest


def _picture(width: int = 1920, height: int = 1080) -> np.ndarray:
    """Green ground with a shaded lake right of x = 55% of the width."""
    image = np.zeros((height, width, 3), np.uint8)
    image[:] = GRASS
    image[:, int(width * 0.55) :] = SHADED_WATER
    return image


def _node(number: int, x: float, y: float, size: float = 38.7) -> dict:
    return {"id": number, "label": "map_node_grass", "bbox": [x - size / 2, y - size / 2, size, size]}


@pytest.mark.parametrize("scale", [1.0, 4 / 3])  # 1080p and 1440p
def test_a_node_on_a_shaded_shore_gets_the_hint_and_one_inland_does_not(scale: float):
    image = _picture(round(1920 * scale), round(1080 * scale))
    shore, inland = _node(1, 1030 * scale, 500 * scale), _node(2, 600 * scale, 500 * scale)
    icon = {"id": 3, "label": "icon", "bbox": [600 * scale, 440 * scale, 34 * scale, 34 * scale]}
    hints = haiku_ground.ground_hints(image, [shore, inland, icon])
    assert set(hints) == {1, 2}  # map nodes only
    assert hints[1]["water_hint"] and not hints[2]["water_hint"]
    assert hints[2]["shore"] == 0.0


def test_without_map_nodes_there_is_nothing_to_hint():
    assert haiku_ground.ground_hints(_picture(), [{"id": 1, "label": "icon", "bbox": [1, 1, 5, 5]}]) == {}

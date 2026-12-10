"""The classical ground around each map node candidate, as hints for the Haiku review (``haiku_pack``).

Two readings, both in the detector's 1080p pixels (``core.scale_screenshot``):

- the ring shares and the classical biome guess (``detect.biomes.node_biomes``, the detector's own first guess);
- the shore: the share of water in a wider disc (``HAIKU_SHORE_R``). Here dark teal counts as water too: the ground
  classes take water darker than ``V`` 95 for forest (the forest rule runs last), which is how shaded lake shores
  read as grass. Only this hint counts it so; the detector's classes are unchanged.

``water_hint`` marks a node whose shore share reaches ``HAIKU_SHORE_WATER`` (or the ocean rule's): the reviewer is
pointed at the water, and decides itself (user's rule: a node in a body of water or on its shore is water).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import cv2
import numpy as np

from grand_project import core
from grand_project.detect.biomes import node_biomes
from grand_project.detect.labels import family as label_family

from . import constants as K


def water_mask(img: np.ndarray) -> np.ndarray:
    """Water pixels of a 1080p screenshot: the ground classes' water hue and saturation, darker shade included."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lo, hi = K.HAIKU_WATER_HUE
    return (h >= lo) & (h <= hi) & (s >= K.HAIKU_WATER_MIN_S) & (v >= K.HAIKU_WATER_MIN_V)


def shore_shares(img: np.ndarray, bad: np.ndarray, points: np.ndarray, radius: float) -> list[float | None]:
    """The share of water among the usable pixels within ``radius`` of each point (None: too few usable)."""
    water = water_mask(img)
    height, width = water.shape
    r = int(np.ceil(radius))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    disc = np.hypot(xx, yy) <= radius
    out: list[float | None] = []
    for x, y in points:
        X, Y = int(round(x)), int(round(y))
        x0, x1, y0, y1 = max(0, X - r), min(width, X + r + 1), max(0, Y - r), min(height, Y + r + 1)
        if x1 <= x0 or y1 <= y0:
            out.append(None)
            continue
        use = disc[y0 - (Y - r) : y1 - (Y - r), x0 - (X - r) : x1 - (X - r)] & ~bad[y0:y1, x0:x1]
        seen = int(use.sum())
        out.append(None if seen < K.HAIKU_SHORE_MIN_PIXELS else float(water[y0:y1, x0:x1][use].sum()) / seen)
    return out


def ground_hints(raw: np.ndarray, candidates: Sequence[Mapping[str, Any]]) -> dict[int, dict[str, Any]]:
    """Candidate id -> its ground hint, for the map node candidates: ``ground`` (ring shares), ``classical`` (the
    classical biome guess, None when too little ground is seen), ``shore`` (water share within ``HAIKU_SHORE_R``) and
    ``water_hint``.

    Args:
        raw: the screenshot at its own size (BGR); candidates' boxes are in its pixels.
        candidates: ``haiku_pack.candidates``.
    """
    from grand_project.finalize import landmarks as fl  # finalize imports detect: imported late

    nodes = [c for c in candidates if label_family(c["label"]) == "node"]
    if not nodes:
        return {}
    img = core.scale_screenshot(raw)
    sx, sy = raw.shape[1] / img.shape[1], raw.shape[0] / img.shape[0]

    def middle(c: Mapping[str, Any]) -> tuple[float, float]:
        x, y, w, h = c["bbox"]
        return (x + w / 2) / sx, (y + h / 2) / sy

    icons = [{"x": m[0], "y": m[1]} for m in (middle(c) for c in candidates if label_family(c["label"]) == "icon")]
    points = np.array([middle(c) for c in nodes], float)
    guesses = node_biomes(img, [{"x": x, "y": y} for x, y in points], icons)
    _, bad = fl.ground_of(img)
    shores = shore_shares(img, bad, points, K.HAIKU_SHORE_R)
    out = {}
    for c, guess, shore in zip(nodes, guesses, shores, strict=True):
        ocean = guess.shares == {"water": 1.0}
        out[c["id"]] = {
            "ground": {name: round(share, 2) for name, share in guess.shares.items()},
            "classical": guess.biome,
            "shore": None if shore is None else round(shore, 3),
            "water_hint": ocean or (shore is not None and shore >= K.HAIKU_SHORE_WATER),
        }
    return out

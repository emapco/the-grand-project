"""Missed map nodes proposed by the classical map finder, for the Haiku review to verify (``haiku_pack``).

A reviewer model is poor at searching a picture for missed objects but much steadier at judging a drawn box, so the
classical map classifier runs at a low threshold (``HAIKU_FIND_MIN``) and each hit no box covers becomes a candidate
(source ``map_finder``, no store box: ``index`` None). It is added only when the reviewer keeps or relabels it. The
finder skips the game's interface (``core.hud_mask``): a node under it is left to the reviewer and the person.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from grand_project import core
from grand_project.core.frame import detector_size
from grand_project.detect import constants as DK
from grand_project.detect.labels import family as label_family
from grand_project.detect.maps import _keep_best

from . import constants as K
from .model_prelabel import snap


def point_box(label: str, x: float, y: float, image_size: Sequence[int]) -> list[float] | None:
    """The box of ``label``'s class at a point (original px), as the box rules draw it: the fixed sizes are the
    detector's (1080p) pixels, so the point goes there and the box comes back. None for a class without a fixed size
    (a hall: its structure's extent is not a point's) or a box that falls off the picture."""
    name = label_family(label) or label
    if name == "hall":
        return None
    width, height = int(image_size[0]), int(image_size[1])
    dw, dh = detector_size(width, height)
    sx, sy = width / dw, height / dh
    px, py = x / sx, y / sy
    box = snap({"box": [px, py, px, py], "family": name}, dw, dh)
    if box is None:
        return None
    return [round(box[0] * sx, 2), round(box[1] * sy, 2), round(box[2] * sx, 2), round(box[3] * sy, 2)]


def _map_hits(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The map finder's candidate points (1080p px) and their map probability.

    Raises:
        RuntimeError: the classical models are not trained yet.
    """
    from grand_project.detect.models import _models
    from grand_project.detect.pipeline import ensure_models, find_maps

    ensure_models()
    _, points, probability = find_maps(img, _models["maps"])
    return points, probability


def proposals(raw: np.ndarray, candidates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Map node candidates no box covers, numbered on from ``candidates``, best first.

    Args:
        raw: the screenshot at its own size (BGR); boxes are in its pixels.
        candidates: ``haiku_pack.candidates``: the store's boxes.

    Returns:
        New candidates ({"id", "index": None, "label", "bbox", "source", "score"}); [] without trained classical
        models (said so).
    """
    img = core.scale_screenshot(raw)
    try:
        points, probability = _map_hits(img)
    except RuntimeError as error:
        print(f"no map finder proposals: {error}")
        return []
    if not len(points):
        return []
    sx = raw.shape[1] / img.shape[1]
    taken, icons = [], []
    for c in candidates:
        x, y, w, h = c["bbox"]
        name = label_family(c["label"])
        if name in ("node", "citadel"):
            taken.append(((x + w / 2) / sx, (y + h / 2) / sx))
        elif name == "tower":
            taken.append(((x + w / 2) / sx, (y + h) / sx))  # its map node is at its foot
        elif name == "icon":
            icons.append(((x + w / 2) / sx, (y + h / 2) / sx))
    found = []
    for i in _keep_best(points, probability, K.HAIKU_FIND_MIN, DK.MAP_MERGE):
        x, y = float(points[i][0]), float(points[i][1])
        if any(np.hypot(x - a, y - b) <= DK.MAP_MERGE for a, b in taken):
            continue
        if any(np.hypot(x - a, y - b) <= K.HAIKU_FIND_ICON_REACH for a, b in icons):
            continue
        found.append((x, y, float(probability[i])))
    out: list[dict[str, Any]] = []
    first = max((c["id"] for c in candidates), default=0) + 1
    for x, y, score in found:
        # no biome guessed for it: the reviewer judges the ground, rather than keeping a guess offered to it (the
        # classical guess, still in the task's ``classical``, read the white interface text as mountain)
        label = "map_node"
        bbox = point_box(label, x * sx, y * sx, (raw.shape[1], raw.shape[0]))
        if bbox is None:
            continue
        out.append(
            {
                "id": first + len(out),
                "index": None,
                "label": label,
                "bbox": bbox,
                "source": K.HAIKU_FINDER_SOURCE,
                "score": round(score, 3),
            }
        )
    return out

"""The Haiku review's pictures: every box in its class's colour (``RF_DETR_LABEL_INFO``, as the annotator page draws
it) with a short class name beside it, so a class is checked at a glance without opening ``task.json``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import cv2
import numpy as np

from grand_project.detect import constants as DK
from grand_project.detect.labels import export_class

from . import constants as K


def colour(label: str) -> tuple[int, int, int]:
    """A label's BGR colour (a named icon takes the icon class's; a reviewer's own label the fallback)."""
    info = DK.RF_DETR_LABEL_INFO.get(export_class(label) or label)
    return tuple(info["color"]) if info else K.HAIKU_OTHER_COLOR


def short_name(label: str) -> str:
    """A label as short as it stays clear: ``map_node_grass`` -> ``grass``, ``icon_mapboss`` -> ``i:mapboss``."""
    if label in K.HAIKU_SHORT_NAMES:
        return K.HAIKU_SHORT_NAMES[label]
    if label.startswith("map_node_"):
        return label.removeprefix("map_node_")
    if label.startswith("icon_"):
        return "i:" + label.removeprefix("icon_")
    return label.replace("_", " ")


def draw_box(
    picture: np.ndarray, bbox: Sequence[float], label: str, text: str, offset: tuple[float, float], scale: int
) -> None:
    """One box (original px) and its text on a picture showing the screenshot from ``offset``, enlarged ``scale``
    times. The text sits on a dark patch: above an icon, below any other box, so a map node's and its icon's do not
    cover each other."""
    x, y, w, h = bbox
    p0 = (int((x - offset[0]) * scale), int((y - offset[1]) * scale))
    p1 = (int((x + w - offset[0]) * scale), int((y + h - offset[1]) * scale))
    tint = colour(label)
    cv2.rectangle(picture, p0, p1, tint, max(1, scale))
    font, size = cv2.FONT_HERSHEY_SIMPLEX, K.HAIKU_DRAW_FONT_SCALE * (1 + scale) / 3
    (tw, th), base = cv2.getTextSize(text, font, size, 1)
    height, width = picture.shape[:2]
    top = p0[1] - th - base - 2 if (export_class(label) or label) == "icon" else p1[1] + 1
    top = min(max(0, top), height - th - base - 1)
    left = min(max(0, p0[0]), max(0, width - tw - 2))
    cv2.rectangle(picture, (left, top), (left + tw + 1, top + th + base), K.HAIKU_TEXT_BACK, cv2.FILLED)
    cv2.putText(picture, text, (left, top + th + 1), font, size, tint, 1, cv2.LINE_AA)


def draw_candidates(
    picture: np.ndarray, boxes: Sequence[Mapping[str, Any]], offset: tuple[float, float], scale: int
) -> None:
    """A task's candidates, each as ``<id> <class>``: a guess with a ``?``, a map finder proposal with ``NEW``, a
    water hint with ``W``."""
    for c in boxes:
        guess = "?" if c.get("source") in DK.RF_DETR_GUESS_SOURCES else ""
        new = "NEW " if c.get("source") == K.HAIKU_FINDER_SOURCE else ""
        water = " W" if c.get("water_hint") else ""
        text = f"{c['id']} {new}{short_name(c['label'])}{guess}{water}"
        draw_box(picture, c["bbox"], c["label"], text, offset, scale)


def render_result(
    image: np.ndarray, task: Mapping[str, Any], boxes: Sequence[Mapping[str, Any]], record: Mapping[str, Any]
) -> np.ndarray:
    """The whole screenshot as a reply would leave it: every box with its class, a relabelled one as ``old>new``, an
    added one with ``+``, a deleted one crossed out, an unsure change with ``?``."""
    scale = K.HAIKU_RESULT_SCALE
    picture = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    before = {tuple(b["bbox"]): str(b.get("label", "")) for b in task["boxes"] if b.get("bbox")}
    hinted = {tuple(c["bbox"]) for c in task["candidates"] if c.get("water_hint")}
    for box in boxes:
        if not box.get("bbox"):
            continue
        label = str(box.get("label", ""))
        old = before.get(tuple(box["bbox"]))
        if old is None:
            text = f"+ {short_name(label)}"
        elif old != label:
            text = f"{short_name(old)}>{short_name(label)}"
        else:
            text = short_name(label)
        if box.get("source") in DK.RF_DETR_GUESS_SOURCES:
            text += "?"
        if tuple(box["bbox"]) in hinted:
            text += " W"
        draw_box(picture, box["bbox"], label, text, (0, 0), scale)
    for box in record["deleted"]:
        x, y, w, h = (v * scale for v in box["bbox"])
        for a, b in (((x, y), (x + w, y + h)), ((x + w, y), (x, y + h))):
            cv2.line(picture, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), K.HAIKU_DELETED_COLOR, 2 * scale)
        draw_box(picture, box["bbox"], str(box["label"]), f"X {short_name(str(box['label']))}", (0, 0), scale)
    return picture

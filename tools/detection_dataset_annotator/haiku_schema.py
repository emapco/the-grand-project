"""The reply a Haiku reviewer writes for one screenshot (``verdicts.json``), and its check.

Shared by ``haiku_pack`` (which writes the task and the schema text a reviewer reads) and ``haiku_apply`` (which reads
the replies back). A reply that breaks this schema is refused whole: nothing of it is applied.

    {
      "prompt_version": "haiku-review-1",
      "key": "<screenshot key>",
      "edit_version": 3,
      "verdicts": [{"id": 4, "verdict": "relabel", "label": "map_node_grass", "confidence": 0.8}],
      "missed":   [{"tile": 2, "x": 120.5, "y": 80.0, "label": "icon", "confidence": 0.7}]
    }

``verdicts`` covers every candidate box id of the task (keep, relabel with a registry label, or delete). ``missed``
points are in the tile's own pixels (the tile is not enlarged): ``haiku_apply`` adds the tile's origin and snaps the
point to the box rules of its class. Haiku never gives a box size or a screenshot position of its own.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from grand_project.detect.labels import known

VERDICT_KEEP = "keep"
VERDICT_RELABEL = "relabel"
VERDICT_DELETE = "delete"
VERDICTS = (VERDICT_KEEP, VERDICT_RELABEL, VERDICT_DELETE)


class BadReply(ValueError):
    """A reply that does not follow the schema (``check``): the message says which part is wrong."""


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise BadReply(f"{name} must be a number, not {value!r}")
    return float(value)


def _confidence(entry: Mapping[str, Any], where: str) -> float:
    value = _number(entry.get("confidence"), f"{where}: confidence")
    if not 0.0 <= value <= 1.0:
        raise BadReply(f"{where}: confidence {value} is outside 0..1")
    return value


def check(reply: Mapping[str, Any], task: Mapping[str, Any]) -> tuple[list[dict], list[dict]]:
    """A reply's verdicts and missed points, checked against the task it answers.

    Args:
        reply: the parsed ``verdicts.json``.
        task: the screenshot's ``task.json`` (``haiku_pack``): its candidate ids, its tile count, its prompt version.

    Returns:
        (verdicts, missed): the checked entries, in the reply's order.

    Raises:
        BadReply: any part of the reply is wrong (nothing of it may be applied).
    """
    if reply.get("prompt_version") != task.get("prompt_version"):
        raise BadReply(f"prompt_version {reply.get('prompt_version')!r} is not {task.get('prompt_version')!r}")
    if reply.get("key") != task.get("key"):
        raise BadReply(f"key {reply.get('key')!r} is not the task's {task.get('key')!r}")
    if reply.get("edit_version") != task.get("edit_version"):
        raise BadReply("edit_version differs: the screenshot changed after the task was packed")
    ids = {c["id"] for c in task.get("candidates", [])}
    verdicts = reply.get("verdicts")
    if not isinstance(verdicts, list):
        raise BadReply("verdicts must be a list")
    seen: set[int] = set()
    checked = []
    for entry in verdicts:
        if not isinstance(entry, Mapping):
            raise BadReply(f"a verdict must be an object, not {entry!r}")
        box = entry.get("id")
        where = f"verdict for box {box!r}"
        if isinstance(box, bool) or not isinstance(box, int) or box not in ids:
            raise BadReply(f"{where}: no candidate box with this id in the task")
        if box in seen:
            raise BadReply(f"{where}: given twice")
        seen.add(box)
        verdict = entry.get("verdict")
        if verdict not in VERDICTS:
            raise BadReply(f"{where}: verdict {verdict!r} is not one of {VERDICTS}")
        label = entry.get("label")
        if verdict == VERDICT_RELABEL:
            if not isinstance(label, str) or not known(label):
                raise BadReply(f"{where}: relabel needs a registry label, not {label!r}")
        elif label is not None:
            raise BadReply(f"{where}: only relabel takes a label")
        checked.append({"id": box, "verdict": verdict, "label": label, "confidence": _confidence(entry, where)})
    if len(seen) != len(ids):
        missing = sorted(ids - seen)
        raise BadReply(f"verdicts miss box ids {missing}: every candidate needs one")
    missed_in = reply.get("missed", [])
    if not isinstance(missed_in, list):
        raise BadReply("missed must be a list")
    tiles = int(task.get("tile_count", 0))
    missed = []
    for entry in missed_in:
        if not isinstance(entry, Mapping):
            raise BadReply(f"a missed point must be an object, not {entry!r}")
        tile = entry.get("tile")
        where = f"missed point on tile {tile!r}"
        if isinstance(tile, bool) or not isinstance(tile, int) or not 0 <= tile < tiles:
            raise BadReply(f"{where}: no such tile (the task has {tiles})")
        label = entry.get("label")
        if not isinstance(label, str) or not known(label):
            raise BadReply(f"{where}: needs a registry label, not {label!r}")
        missed.append(
            {
                "tile": tile,
                "x": _number(entry.get("x"), f"{where}: x"),
                "y": _number(entry.get("y"), f"{where}: y"),
                "label": label,
                "confidence": _confidence(entry, where),
            }
        )
    return checked, missed


__all__ = ["BadReply", "VERDICTS", "VERDICT_DELETE", "VERDICT_KEEP", "VERDICT_RELABEL", "check"]

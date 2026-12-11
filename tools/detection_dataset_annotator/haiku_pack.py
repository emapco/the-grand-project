"""Haiku first review, step 1: pack screenshots into review tasks a Haiku subagent reads (see the annotator README).

    python -m tools.detection_dataset_annotator.haiku_pack [--limit N] [--out DIR] [--dry-run]

For each chosen screenshot it writes, under ``DIR/<key>/``:

- ``groups/gNN.png``: the nearby candidate boxes (the store's current boxes), cropped with their margin, enlarged and
  numbered. The reviewer keeps, relabels or deletes each numbered box.
- ``tiles/tNN.png``: overlapping tiles of the whole screenshot, with every current box drawn. The reviewer lists the
  objects no box covers (``missed``).
- ``task.json``: the candidate ids and their current labels, the groups and tiles, the store's ``edit_version`` (a
  reply made for an older one is refused by ``haiku_apply``) and the class sheet.

Packed are unreviewed, detected screenshots of one split (``--split``, training by default) with no reviewer's box and
not seeded by a hand truth; ones packed in the folder already, and a ``--model``'s training screenshots, are left out.
Validation and test may be packed too: a person reviews every draft before it counts (user's rule for the Haiku
review; RF-DETR model pre-labels stay training only).

The packed boxes are the store's own, plus the classical map finder's proposals for missed nodes
(``haiku_finder``). Nothing is written to the store here.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from grand_project.detect import constants as DK

from . import constants as K
from . import haiku_draw, haiku_finder, haiku_ground, haiku_schema

Candidate = dict[str, Any]
"""One box of a task: ``{"id", "index", "label", "bbox": [x, y, w, h] (original px), "source"}``; ``id`` numbers
them 1.., ``index`` is the box's place in the store's boxes."""


def select(
    items: Iterable[tuple[str, Mapping[str, Any]]],
    *,
    skip: Iterable[str] = (),
    limit: int | None = None,
    split: str = "train",
    spread: bool = False,
):
    """The screenshots to pack, in store order: unreviewed, detected, of ``split``, no reviewer's box, not seeded by a
    hand truth, without a first-review draft (``haiku_apply --undo`` takes one back), not among ``skip`` (paths: a
    model's own training screenshots, or ones packed already). With ``spread`` the ``limit`` are taken evenly through
    the list rather than from its start (neighbouring screenshots overlap)."""
    skipped = set(skip)
    out = []
    for key, item in items:
        if not item.get("detected") or item.get("reviewed") or item.get("split") != split:
            continue
        if key in skipped or item.get("source") in skipped or item.get(K.ANNOTATOR_TRUTH_MARK):
            continue
        if item.get(K.HAIKU_REVIEW_FIELD):
            continue
        if any(a.get("source") == K.ANNOTATOR_MANUAL_SOURCE for a in item.get("annotations", [])):
            continue
        out.append((key, item))
    if limit is None or len(out) <= limit:
        return out
    if spread:
        return [out[int((n + 0.5) * len(out) / limit)] for n in range(limit)]
    return out[:limit]


def _valid_bbox(bbox: Any) -> bool:
    if not isinstance(bbox, list | tuple) or len(bbox) != 4 or any(v is None for v in bbox):
        return False
    x, y, w, h = (float(v) for v in bbox)
    return bool(np.isfinite([x, y, w, h]).all()) and w > 0 and h > 0


def candidates(item: Mapping[str, Any]) -> list[Candidate]:
    """The screenshot's boxes as task candidates, numbered in the store's order. Boxes without a usable box are left
    out (they cannot be drawn, so no verdict could be given for them)."""
    out: list[Candidate] = []
    for index, annotation in enumerate(item.get("annotations", [])):
        if not _valid_bbox(annotation.get("bbox")):
            continue
        out.append(
            {
                "id": len(out) + 1,
                "index": index,
                "label": str(annotation.get("label", "")),
                "bbox": [float(v) for v in annotation["bbox"]],
                "source": str(annotation.get("source", "")),
            }
        )
    return out


def _middle(candidate: Candidate) -> tuple[float, float]:
    x, y, w, h = candidate["bbox"]
    return x + w / 2, y + h / 2


def group(cands: Sequence[Candidate]) -> list[list[Candidate]]:
    """Candidates grouped by nearness: a group grows from its first box to the others within ``HAIKU_GROUP_REACH`` of
    any member, up to ``HAIKU_GROUP_SIZE`` boxes. Every candidate is in exactly one group."""
    left = sorted(cands, key=lambda c: (_middle(c)[1], _middle(c)[0]))
    groups: list[list[Candidate]] = []
    while left:
        members = [left.pop(0)]
        grown = True
        while grown and len(members) < K.HAIKU_GROUP_SIZE:
            grown = False
            for other in list(left):
                if len(members) >= K.HAIKU_GROUP_SIZE:
                    break
                near = any(
                    np.hypot(_middle(other)[0] - _middle(m)[0], _middle(other)[1] - _middle(m)[1])
                    <= K.HAIKU_GROUP_REACH
                    for m in members
                )
                if near:
                    members.append(other)
                    left.remove(other)
                    grown = True
        groups.append(members)
    return groups


def window(boxes: Sequence[Candidate], margin: float, width: int, height: int) -> tuple[int, int, int, int]:
    """The crop window (x0, y0, x1, y1), whole pixels, around ``boxes`` with ``margin``, inside the picture."""
    x0 = min(c["bbox"][0] for c in boxes) - margin
    y0 = min(c["bbox"][1] for c in boxes) - margin
    x1 = max(c["bbox"][0] + c["bbox"][2] for c in boxes) + margin
    y1 = max(c["bbox"][1] + c["bbox"][3] for c in boxes) + margin
    return (
        int(max(0, np.floor(x0))),
        int(max(0, np.floor(y0))),
        int(min(width, np.ceil(x1))),
        int(min(height, np.ceil(y1))),
    )


def tile_origins(width: int, height: int) -> list[tuple[int, int]]:
    """Top-left corners of the overlapping tiles that cover the picture (the last one reaches its far edge)."""

    def starts(length: int) -> list[int]:
        if length <= K.HAIKU_TILE_SIZE:
            return [0]
        last = length - K.HAIKU_TILE_SIZE
        values = list(range(0, last, K.HAIKU_TILE_STRIDE))
        if values[-1] != last:
            values.append(last)
        return values

    return [(x, y) for y in starts(height) for x in starts(width)]


def render_group(image: np.ndarray, members: Sequence[Candidate]) -> np.ndarray:
    """A group's crop: its boxes with their margin, enlarged ``HAIKU_GROUP_SCALE`` times, numbered."""
    height, width = image.shape[:2]
    x0, y0, x1, y1 = window(members, K.HAIKU_GROUP_MARGIN, width, height)
    scale = K.HAIKU_GROUP_SCALE
    picture = cv2.resize(image[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    haiku_draw.draw_candidates(picture, members, (x0, y0), scale)
    return picture


def render_tile(image: np.ndarray, origin: tuple[int, int], everything: Sequence[Candidate]) -> np.ndarray:
    """A tile of the screenshot at its own size, with every box that lies on it drawn and numbered."""
    x0, y0 = origin
    height, width = image.shape[:2]
    x1, y1 = min(width, x0 + K.HAIKU_TILE_SIZE), min(height, y0 + K.HAIKU_TILE_SIZE)
    picture = image[y0:y1, x0:x1].copy()
    on_tile = [c for c in everything if _overlaps(c["bbox"], (x0, y0, x1, y1))]
    haiku_draw.draw_candidates(picture, on_tile, (x0, y0), 1)
    return picture


def _overlaps(bbox: Sequence[float], rect: tuple[int, int, int, int]) -> bool:
    x, y, w, h = bbox
    return x < rect[2] and x + w > rect[0] and y < rect[3] and y + h > rect[1]


def class_sheet() -> list[dict[str, str]]:
    """The labels a reviewer may give, with what each one means (``RF_DETR_LABEL_INFO``)."""
    return [
        {"label": name, "title": str(info["title"]), "rule": str(info["rule"])}
        for name, info in DK.RF_DETR_LABEL_INFO.items()
    ]


def pack(
    key: str,
    item: Mapping[str, Any],
    image: np.ndarray,
    digest: str,
    out_dir: Path,
    *,
    proposals: bool = True,
    reviewer: str = K.HAIKU_REVIEWER,
) -> dict[str, Any]:
    """Write one screenshot's task (groups, tiles, ``task.json``) under ``out_dir / key``, return the task. ``digest``
    is the SHA-256 of the bytes ``image`` was decoded from; without ``proposals`` the task holds the store's boxes
    only (a recheck of boxes already reviewed). ``reviewer`` names the model the task is for (``HAIKU_REVIEWERS``)."""
    cands = candidates(item)
    if proposals:
        cands += haiku_finder.proposals(image, cands)
    hints = haiku_ground.ground_hints(image, cands)
    cands = [{**c, **hints.get(c["id"], {})} for c in cands]
    folder = out_dir / key
    (folder / "groups").mkdir(parents=True, exist_ok=True)
    (folder / "tiles").mkdir(parents=True, exist_ok=True)
    groups = []
    for number, members in enumerate(group(cands), start=1):
        name = f"groups/g{number:02d}.png"
        cv2.imwrite(str(folder / name), render_group(image, members))
        groups.append({"group": number, "file": name, "ids": [c["id"] for c in members]})
    origins = tile_origins(image.shape[1], image.shape[0])
    tiles = []
    for number, origin in enumerate(origins):
        name = f"tiles/t{number:02d}.png"
        cv2.imwrite(str(folder / name), render_tile(image, origin, cands))
        tiles.append({"tile": number, "file": name, "origin": list(origin)})
    task = {
        "prompt_version": K.HAIKU_PROMPT_VERSION,
        "reviewer": dict(K.HAIKU_REVIEWERS[reviewer]),
        "key": key,
        "path": str(item.get("path", "")),
        "split": str(item.get("split") or "train"),
        "edit_version": int(item.get("edit_version", 0)),
        "image_size": [int(image.shape[1]), int(image.shape[0])],
        "image_sha256": digest,
        "candidates": cands,
        # the store's boxes as packed: haiku_apply saves only while they are still these (a person's edit since wins)
        "boxes": [dict(a) for a in item.get("annotations", [])],
        "groups": groups,
        "tiles": tiles,
        "tile_count": len(tiles),
        "classes": class_sheet(),
        "reply": {"file": "verdicts.json", "schema": haiku_schema.__doc__},
    }
    (folder / K.HAIKU_TASK_FILE).write_text(json.dumps(task, indent=1, ensure_ascii=False), encoding="utf-8")
    return task


def main(argv: list[str] | None = None) -> int:
    """Pack the eligible screenshots of the annotator's store into review tasks."""
    from .detection import read_with_digest
    from .state import resolve_path
    from .store import ReviewStore

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None, help="pack at most this many screenshots")
    parser.add_argument("--out", default=None, help="the folder the tasks go to (default: <output>/haiku)")
    parser.add_argument("--output-dir", default=K.ANNOTATOR_DEFAULT_OUTPUT_DIR, help="the annotator's output folder")
    parser.add_argument("--model", default=None, help="a model folder whose training screenshots are left out")
    parser.add_argument("--split", default="train", choices=("train", "validation", "test"), help="whose screenshots")
    parser.add_argument("--spread", action="store_true", help="take --limit evenly through the list, not its start")
    parser.add_argument("--keys", default=None, help="comma-separated screenshot keys: pack exactly these (a recheck)")
    parser.add_argument("--no-proposals", action="store_true", help="the store's boxes only, no map finder proposals")
    parser.add_argument(
        "--reviewer", default=K.HAIKU_REVIEWER, choices=tuple(K.HAIKU_REVIEWERS), help="the model the tasks are for"
    )
    parser.add_argument("--dry-run", action="store_true", help="say what would be packed, write nothing")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be 0 or more")
    output = resolve_path(args.output_dir)
    store_path = output / K.ANNOTATOR_STORE_FILE
    if not store_path.is_file():
        print(f"0 screenshots packed: no annotator store at {store_path}")
        return 0
    out_dir = resolve_path(args.out) if args.out else output / K.HAIKU_PACK_DIR
    skip: list[str] = []
    if args.model:
        from .model_prelabel import checkpoint_state

        _, trained = checkpoint_state(resolve_path(args.model))
        if trained is None:
            raise SystemExit(f"{args.model} lists no training screenshots: cannot leave its own out")
        skip = list(trained)
    with ReviewStore.open(store_path, read_only=True) as store:
        packed_before = [f.parent.name for f in out_dir.glob(f"*/{K.HAIKU_TASK_FILE}")]  # a later run goes on
        skip = [*skip, *packed_before]
        if args.keys:
            # a recheck of named screenshots (still unreviewed: a person's review is never reopened)
            wanted = [k.strip() for k in args.keys.split(",") if k.strip()]
            chosen = [(k, store.item(k)) for k in wanted if k not in packed_before]
            missing = [k for k, item in chosen if item is None or item.get("reviewed")]
            if missing:
                raise SystemExit(f"not in the store, or reviewed already: {', '.join(missing)}")
            drafted = [k for k, item in chosen if item.get(K.HAIKU_REVIEW_FIELD) and not args.no_proposals]
            if drafted:  # a second full review would start from the first one's draft
                raise SystemExit(f"drafted already (haiku_apply --undo takes it back): {', '.join(drafted)}")
        else:
            chosen = select(store.items(), skip=skip, limit=args.limit, split=args.split, spread=args.spread)
        print(f"{len(chosen)} screenshots to pack into {out_dir}")
        if args.dry_run:
            return 0
        packed = 0
        for key, item in chosen:
            read = read_with_digest(Path(item["path"]))
            if read is None:
                print(f"skipped (unreadable): {item['path']}")
                continue
            task = pack(key, item, read[0], read[1], out_dir, proposals=not args.no_proposals, reviewer=args.reviewer)
            packed += 1
            print(
                f"packed {key}: {len(task['candidates'])} boxes, {len(task['groups'])} groups, "
                f"{task['tile_count']} tiles"
            )
    print(f"{packed} screenshots packed into {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

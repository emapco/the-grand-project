"""Haiku first review, step 3: apply the reviewers' replies (``verdicts.json``) to the annotator's store.

    python -m tools.detection_dataset_annotator.haiku_apply DIR [--dry-run] [--output-dir D]
    python -m tools.detection_dataset_annotator.haiku_apply DIR --undo [--keys K1,K2] [--dry-run]

``DIR`` is ``haiku_pack``'s folder. Each screenshot's reply is checked (``haiku_schema.check``); a broken one is
reported and skipped, never half applied. The result is a draft: the screenshot stays unreviewed until a person
confirms it in the annotator (user's rule), and Haiku never sets a box's size or place of its own:

- keep: the box stays as it is;
- relabel: the box gets the new label, source ``haiku`` (``haiku_guess`` below ``HAIKU_SURE``, drawn dotted);
- delete: the box goes, and is kept in the screenshot's ``haiku_review`` record so a person can bring it back;
- a missed point: a box of its class's fixed size at the point (``model_prelabel.snap``'s box rules), unless a box of
  the same family already lies there, or it is an unsure large structure (``HAIKU_LARGE_FAMILIES``).

A map finder proposal (``haiku_finder``) is added when kept or relabelled; deleting it only rejects it.

A screenshot is saved only while it is still as packed: same detection revision, same boxes, unreviewed, still in the
split it was packed from and not reviewed by Haiku before; else it is skipped (a person's edit since wins). The store
is backed up once before the first write.

``--undo`` takes drafts back (to review them again, with another model): a screenshot still the unreviewed draft gets
its boxes as packed again and loses its review and recheck records.

Beside each good reply ``result.png`` shows the screenshot as the reply would leave it (a dry run writes it too).
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from grand_project import core
from grand_project.core.frame import detector_size
from grand_project.detect import constants as DK
from grand_project.detect.labels import family as label_family
from grand_project.detect.maps import map_candidates

from . import constants as K
from . import haiku_draw, haiku_schema
from .haiku_finder import point_box
from .model_prelabel import box_family, corners, match_boxes


def _source(confidence: float) -> str:
    return DK.RF_DETR_SOURCE_HAIKU if confidence >= K.HAIKU_SURE else DK.RF_DETR_SOURCE_HAIKU_GUESS


def base_blobs(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The screenshot's map-base blobs (``detect.maps.map_candidates``): (n, 2) points in its own pixels, and their
    strength."""
    img = core.scale_screenshot(raw)
    points, strength = map_candidates(img)
    return points * (raw.shape[1] / img.shape[1]), strength


def snap_to_base(
    x: float, y: float, blobs: tuple[np.ndarray, np.ndarray] | None, image_size: Sequence[int]
) -> tuple[float, float]:
    """A missed map node's point moved to the brightest map-base blob within ``HAIKU_SNAP_REACH``; kept where it is
    without one (a faded node may give no blob)."""
    if blobs is None or not len(blobs[0]):
        return x, y
    points, strength = blobs
    width, height = int(image_size[0]), int(image_size[1])
    reach = K.HAIKU_SNAP_REACH * width / detector_size(width, height)[0]
    near = np.nonzero(np.hypot(points[:, 0] - x, points[:, 1] - y) <= reach)[0]
    if not len(near):
        return x, y
    best = near[np.argmax(strength[near])]
    return float(points[best, 0]), float(points[best, 1])


def _covered(boxes: Sequence[Mapping[str, Any]], new: Mapping[str, Any]) -> bool:
    """Whether a box of ``new``'s family already lies where it does (within the family's match radius)."""
    name = box_family(new)
    same = [corners(b) for b in boxes if box_family(b) == name and corners(b) is not None]
    radius = DK.RF_DETR_EVAL_RADIUS.get(name, max(DK.RF_DETR_EVAL_RADIUS.values()))
    return bool(match_boxes(same, [corners(new)], radius))


def apply_reply(
    task: Mapping[str, Any],
    verdicts: Sequence[Mapping[str, Any]],
    missed: Sequence[Mapping[str, Any]],
    blobs: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """A screenshot's new boxes from its checked reply, and the review's record.

    Args:
        task: the screenshot's ``task.json`` (its ``boxes`` as packed, its candidates and tiles).
        verdicts: ``haiku_schema.check``'s verdicts.
        missed: its missed points.
        blobs: ``base_blobs`` of the screenshot, to place missed map nodes (None: points are kept as given).

    Returns:
        (boxes, record): the boxes to save, in the store's order with the added ones last; the ``haiku_review``
        record (counts and the deleted boxes).
    """
    boxes = [dict(b) for b in task["boxes"]]
    index_of = {c["id"]: c["index"] for c in task["candidates"]}
    deleted: list[dict[str, Any]] = []
    dropped: set[int] = set()
    relabelled = kept = rejected = 0
    proposed = {c["id"]: c for c in task["candidates"] if c["index"] is None}  # the map finder's: no store box
    accepted: list[dict[str, Any]] = []
    for verdict in verdicts:
        index = index_of[verdict["id"]]
        if index is None:
            if verdict["verdict"] == haiku_schema.VERDICT_DELETE:
                rejected += 1
                continue
            candidate = proposed[verdict["id"]]
            bbox = list(candidate["bbox"])
            accepted.append(
                {
                    "label": verdict["label"] or candidate["label"],
                    "bbox": bbox,
                    "area": round(bbox[2] * bbox[3], 2),
                    "iscrowd": 0,
                    "source": _source(verdict["confidence"]),
                    "score": verdict["confidence"],
                }
            )
        elif verdict["verdict"] == haiku_schema.VERDICT_KEEP:
            kept += 1
        elif verdict["verdict"] == haiku_schema.VERDICT_DELETE:
            deleted.append({**boxes[index], "confidence": verdict["confidence"]})
            dropped.add(index)
        elif verdict["label"] != boxes[index].get("label"):
            boxes[index].update(
                label=verdict["label"], source=_source(verdict["confidence"]), score=verdict["confidence"]
            )
            relabelled += 1
        else:
            kept += 1  # a relabel to the label it has: nothing to change
    out = [b for i, b in enumerate(boxes) if i not in dropped]
    origins = {t["tile"]: t["origin"] for t in task["tiles"]}
    added = duplicates = 0
    held_back: list[dict[str, Any]] = []
    proposals_kept = 0
    for new in accepted:  # before the missed points, so a point on an accepted proposal is its duplicate
        if _covered(out, new):
            duplicates += 1
            continue
        out.append(new)
        added += 1
        proposals_kept += 1
    for point in missed:
        ox, oy = origins[point["tile"]]
        x, y = ox + point["x"], oy + point["y"]
        if label_family(point["label"]) == "node":
            x, y = snap_to_base(x, y, blobs, task["image_size"])
        bbox = point_box(point["label"], x, y, task["image_size"])
        if bbox is None:
            continue
        large = (label_family(point["label"]) or point["label"]) in K.HAIKU_LARGE_FAMILIES
        if large and point["confidence"] < K.HAIKU_SURE:
            held_back.append({"label": point["label"], "bbox": bbox, "confidence": point["confidence"]})
            continue
        new = {
            "label": point["label"],
            "bbox": bbox,
            "area": round(bbox[2] * bbox[3], 2),
            "iscrowd": 0,
            "source": _source(point["confidence"]),
            "score": point["confidence"],
        }
        if _covered(out, new):  # a tile overlap names one object twice, or a box Haiku missed
            duplicates += 1
            continue
        out.append(new)
        added += 1
    record = {
        "prompt_version": task["prompt_version"],
        **(task.get("reviewer") or K.HAIKU_REVIEWERS[K.HAIKU_REVIEWER]),  # model, effort
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "kept": kept,
        "relabelled": relabelled,
        "deleted": deleted,
        "added": added,
        "proposals_kept": proposals_kept,  # of the added: the map finder's the reviewer accepted
        "proposals_rejected": rejected,
        "duplicates": duplicates,
        "held_back": held_back,  # unsure large structures, for a person to look for
    }
    return out, record


def _backup(store: Any, store_path: Path, name: str = "before-haiku") -> Path:
    """Back the store up under a new name beside it (a second backup within the same second gets a number)."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for number in range(100):
        suffix = "" if number == 0 else f"-{number}"
        target = store_path.with_name(f"review_state.{name}-{stamp}{suffix}.sqlite3")
        try:
            store.backup(target)
        except FileExistsError:
            continue
        return target
    raise FileExistsError(f"no free backup name for {stamp} beside {store_path}")


def read_packed(task: Mapping[str, Any]) -> np.ndarray | None:
    """The screenshot a task was packed from; None when it cannot be read or is no longer that file."""
    from .detection import read_with_digest

    read = read_with_digest(Path(task["path"])) if task.get("path") else None
    return None if read is None or read[1] != task.get("image_sha256") else read[0]


def write_result(
    task_dir: Path,
    image: np.ndarray,
    task: Mapping[str, Any],
    boxes: Sequence[Mapping[str, Any]],
    record: Mapping[str, Any],
) -> Path:
    """Write ``result.png`` (``haiku_draw.render_result``) in a screenshot's pack folder."""
    target = task_dir / K.HAIKU_RESULT_FILE
    cv2.imwrite(str(target), haiku_draw.render_result(image, task, boxes, record))
    return target


def only_relabels(task: Mapping[str, Any], verdicts: Sequence[Mapping[str, Any]], label: str) -> list[dict[str, Any]]:
    """A recheck's verdicts cut down to what it may change: a store map node box relabelled to ``label``; every other
    verdict (a delete, another relabel, a proposal's) becomes ``keep``."""
    boxes = {c["id"]: c for c in task["candidates"]}
    out = []
    for verdict in verdicts:
        box = boxes[verdict["id"]]
        allowed = (
            verdict["verdict"] == haiku_schema.VERDICT_RELABEL
            and verdict["label"] == label
            and box["index"] is not None
            and label_family(box["label"]) == "node"
        )
        out.append(dict(verdict) if allowed else {**verdict, "verdict": haiku_schema.VERDICT_KEEP, "label": None})
    return out


def still_the_draft(current: Sequence[Mapping[str, Any]], draft: Sequence[Mapping[str, Any]], rechecked: bool) -> bool:
    """Whether a screenshot's boxes are still the ones the apply left (``draft``): same places and labels, nothing added
    or removed. With ``rechecked`` (a Breach recheck ran since) a draft box may now be plain ``map_node``."""

    def place(box: Mapping[str, Any]) -> tuple[float, ...]:
        return tuple(round(float(v), 1) for v in box["bbox"] or ())

    if len(current) != len(draft):
        return False
    for now, then in zip(sorted(current, key=place), sorted(draft, key=place), strict=True):
        if place(now) != place(then) or now.get("source") == K.ANNOTATOR_MANUAL_SOURCE:
            return False
        if now["label"] != then["label"] and not (rechecked and now["label"] == "map_node"):
            return False
    return True


def undo(pack: Path, store_path: Path, keys: Sequence[str] | None, *, dry_run: bool) -> int:
    """Take the drafts of a pack folder's screenshots (``keys``: only these) back: the boxes as packed, and no review or
    recheck record. Only while a screenshot is still the unreviewed draft (a person's edit since wins); the store is
    backed up before the first write. Returns how many were (or would be) restored."""
    from .store import ReviewStore

    tasks = []
    for task_file in sorted(pack.glob(f"*/{K.HAIKU_TASK_FILE}")):
        if keys is None or task_file.parent.name in keys:
            tasks.append((task_file, json.loads(task_file.read_text(encoding="utf-8"))))
    for key in sorted(set(keys or ()) - {task["key"] for _, task in tasks}):
        print(f"skipped (not in this pack folder) {key}")
    restored = 0
    backed_up = False
    with ReviewStore.open(store_path, read_only=dry_run) as store:
        for task_file, task in tasks:
            key = task["key"]
            item = store.item(key)
            reply_file = task_file.with_name(K.HAIKU_REPLY_FILE)
            if item is None or K.HAIKU_REVIEW_FIELD not in item or not reply_file.is_file():
                print(f"skipped (no draft of this pack) {key}")
                continue
            verdicts, missed = haiku_schema.check(json.loads(reply_file.read_text(encoding="utf-8")), task)
            # the screenshot only says where a missed node's box was snapped to
            image = read_packed(task) if missed else None
            if missed and image is None:
                print(f"skipped (screenshot unreadable or changed) {key}")
                continue
            draft = apply_reply(task, verdicts, missed, None if image is None else base_blobs(image))[0]
            rechecked = K.HAIKU_BREACH_FIELD in item
            if item.get("reviewed") or not still_the_draft(item.get("annotations", []), draft, rechecked):
                print(f"skipped (reviewed or edited since the draft) {key}")
                continue
            if dry_run:
                print(f"would restore {key}")
                restored += 1
                continue
            if not backed_up:
                print(f"store backed up to {_backup(store, store_path, 'before-haiku-undo')}")
                backed_up = True
            if store.save_review(
                key,
                task["edit_version"],
                annotations=task["boxes"],
                extra={K.HAIKU_REVIEW_FIELD: None, K.HAIKU_BREACH_FIELD: None},
                expect_boxes=item.get("annotations", []),
                expect_reviewed=False,
                marked={K.HAIKU_REVIEW_FIELD: item[K.HAIKU_REVIEW_FIELD]},
                split=task.get("split", "train"),
            ):
                print(f"restored {key}")
                restored += 1
            else:
                print(f"skipped (changed meanwhile) {key}")
    print(f"{'would restore' if dry_run else 'restored'} {restored} of {len(tasks)} screenshots")
    return restored


def main(argv: list[str] | None = None) -> int:
    """Apply the replies under a pack folder to the annotator's store."""
    from .state import resolve_path
    from .store import ReviewStore

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pack", help="haiku_pack's folder")
    parser.add_argument("--output-dir", default=K.ANNOTATOR_DEFAULT_OUTPUT_DIR, help="the annotator's output folder")
    parser.add_argument("--dry-run", action="store_true", help="check the replies and count, change nothing")
    parser.add_argument("--only-relabel", default=None, help="a recheck: apply only map node relabels to this label")
    parser.add_argument(
        "--record", default=K.HAIKU_REVIEW_FIELD, help="the screenshot field the run is recorded in (one apply each)"
    )
    parser.add_argument("--undo", action="store_true", help="take the pack's drafts back (the boxes as packed)")
    parser.add_argument("--keys", default=None, help="with --undo: only these comma-separated screenshot keys")
    args = parser.parse_args(argv)
    if args.keys and not args.undo:
        parser.error("--keys goes with --undo")
    if args.only_relabel and args.record == K.HAIKU_REVIEW_FIELD:
        parser.error("a recheck (--only-relabel) records under its own --record field")
    pack = resolve_path(args.pack)
    store_path = resolve_path(args.output_dir) / K.ANNOTATOR_STORE_FILE
    if not store_path.is_file():
        raise SystemExit(f"no annotator store at {store_path}")
    if args.undo:
        keys = [k.strip() for k in args.keys.split(",") if k.strip()] if args.keys else None
        undo(pack, store_path, keys, dry_run=args.dry_run)
        return 0
    with ReviewStore.open(store_path, read_only=True) as store:
        done = {key for key, item in store.items() if args.record in item}
    ready = []
    for task_file in sorted(pack.glob(f"*/{K.HAIKU_TASK_FILE}")):
        if task_file.parent.name in done:  # before any work: a pack folder keeps every screenshot ever applied
            print(f"skipped (reviewed by Haiku already) {task_file.parent.name}")
            continue
        reply_file = task_file.with_name(K.HAIKU_REPLY_FILE)
        if not reply_file.is_file():
            print(f"no reply yet: {task_file.parent.name}")
            continue
        task = json.loads(task_file.read_text(encoding="utf-8"))
        try:
            reply = json.loads(reply_file.read_text(encoding="utf-8"))
            verdicts, missed = haiku_schema.check(reply, task)
        except (json.JSONDecodeError, haiku_schema.BadReply) as error:
            print(f"skipped (bad reply) {task['key']}: {error}")
            continue
        if args.only_relabel:
            verdicts, missed = only_relabels(task, verdicts, args.only_relabel), []
        image = read_packed(task)
        boxes, record = apply_reply(task, verdicts, missed, None if image is None else base_blobs(image))
        picture = None if image is None else write_result(task_file.parent, image, task, boxes, record)
        print(f"picture of {task['key']}: {picture or 'none (screenshot unreadable or changed)'}")
        ready.append((task, boxes, record))
    totals = {"kept": 0, "relabelled": 0, "deleted": 0, "added": 0}
    saved = 0
    with ReviewStore.open(store_path, read_only=args.dry_run) as store:
        todo = []
        for entry in ready:
            item = store.item(entry[0]["key"])
            if item is None or args.record in item:
                print(f"skipped (not in the store, or reviewed by Haiku already) {entry[0]['key']}")
                continue
            todo.append(entry)
        if todo and not args.dry_run:
            print(f"store backed up to {_backup(store, store_path)}")
        for task, boxes, record in todo:
            counts = {name: len(v) if isinstance(v, list) else v for name, v in record.items() if name in totals}
            line = ", ".join(f"{n} {counts[n]}" for n in totals)
            if args.dry_run:
                print(f"would apply {task['key']}: {line}")
            elif store.save_review(
                task["key"],
                task["edit_version"],
                annotations=boxes,
                extra={args.record: record},
                expect_boxes=task["boxes"],
                expect_reviewed=False,
                unmarked=(args.record,),
                split=task.get("split", "train"),  # a split changed since the pack: not what was asked for
            ):
                print(f"applied {task['key']}: {line}")
            else:
                print(f"skipped (changed since packed) {task['key']}")
                continue
            saved += 1
            for name in totals:
                totals[name] += counts[name]
    verb = "would apply" if args.dry_run else "applied"
    print(f"{verb} {saved} of {len(ready)} replies: " + ", ".join(f"{n} {v}" for n, v in totals.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

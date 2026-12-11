"""Haiku first review, step 1 (tools/detection_dataset_annotator/haiku_pack.py): which screenshots are packed, the
candidates, the groups and tiles, and the task record a reply is checked against (haiku_schema)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tools.detection_dataset_annotator import constants as K
from tools.detection_dataset_annotator import haiku_finder, haiku_pack, haiku_schema


@pytest.fixture(autouse=True)
def _no_map_finder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(haiku_finder, "_map_hits", lambda img: (np.zeros((0, 2)), np.zeros(0)))


def _box(label: str, x: float, y: float, size: float = 30.0, source: str = "classical") -> dict:
    return {"label": label, "bbox": [x - size / 2, y - size / 2, size, size], "source": source}


def _item(annotations: list[dict], **fields) -> dict:
    base = {"detected": True, "reviewed": False, "split": "train", "annotations": annotations, "edit_version": 2}
    return {**base, **fields}


def test_select_takes_only_unreviewed_training_screenshots_without_manual_or_truth():
    items = [
        ("ok", _item([_box("icon", 10, 10)])),
        ("reviewed", _item([_box("icon", 10, 10)], reviewed=True)),
        ("validation", _item([_box("icon", 10, 10)], split="val")),
        ("undetected", _item([_box("icon", 10, 10)], detected=False)),
        ("manual", _item([_box("icon", 10, 10, source=K.ANNOTATOR_MANUAL_SOURCE)])),
        ("truth", _item([_box("icon", 10, 10)], **{K.ANNOTATOR_TRUTH_MARK: {"a": 1}})),
        ("trained", _item([_box("icon", 10, 10)])),
        ("drafted", _item([_box("icon", 10, 10)], **{K.HAIKU_REVIEW_FIELD: {"model": "m"}})),
    ]
    chosen = [key for key, _ in haiku_pack.select(items, skip={"trained"})]
    assert chosen == ["ok"]


def test_select_keeps_pre_labelled_screenshots():
    # the ones model pre-labels already went to are exactly what a review should look at
    items = [("pre", _item([_box("icon", 10, 10)], **{K.ANNOTATOR_PRELABEL_FIELD: {"source": "rf_detr"}}))]
    assert [key for key, _ in haiku_pack.select(items)] == ["pre"]


def test_select_respects_limit_in_store_order():
    items = [(f"k{i}", _item([])) for i in range(5)]
    assert [key for key, _ in haiku_pack.select(items, limit=2)] == ["k0", "k1"]


def test_candidates_are_numbered_in_store_order_and_skip_unusable_boxes():
    item = _item(
        [
            _box("icon", 10, 10),
            {"label": "icon", "bbox": [1, 2, 0, 5], "source": "classical"},  # zero width: cannot be drawn
            {"label": "tower", "bbox": None, "source": "classical"},
            _box("map_node_grass", 50, 50, source="rf_detr"),
        ]
    )
    cands = haiku_pack.candidates(item)
    assert [c["id"] for c in cands] == [1, 2]
    assert [c["label"] for c in cands] == ["icon", "map_node_grass"]
    assert cands[1]["source"] == "rf_detr"


def test_group_puts_every_candidate_in_exactly_one_group_and_caps_its_size():
    cands = [
        {"id": i, "label": "icon", "bbox": [i * 3.0, 0.0, 10.0, 10.0], "source": "classical"} for i in range(1, 21)
    ]
    groups = haiku_pack.group(cands)
    ids = sorted(c["id"] for g in groups for c in g)
    assert ids == list(range(1, 21))
    assert all(len(g) <= K.HAIKU_GROUP_SIZE for g in groups)


def test_group_keeps_far_apart_boxes_apart():
    near = [{"id": 1, "label": "icon", "bbox": [0, 0, 10, 10], "source": "c"}]
    far = [{"id": 2, "label": "icon", "bbox": [1000, 1000, 10, 10], "source": "c"}]
    assert len(haiku_pack.group(near + far)) == 2


def test_window_is_inside_the_picture_and_has_margin():
    box = {"id": 1, "label": "icon", "bbox": [5, 5, 10, 10], "source": "c"}
    x0, y0, x1, y1 = haiku_pack.window([box], K.HAIKU_GROUP_MARGIN, 300, 200)
    assert (x0, y0) == (0, 0)  # the margin would reach past the top-left corner
    assert x1 <= 300
    assert y1 <= 200


def test_tile_origins_cover_the_picture_with_overlap():
    width, height = 1000, 700
    origins = haiku_pack.tile_origins(width, height)
    covered_x = max(x for x, _ in origins) + K.HAIKU_TILE_SIZE
    covered_y = max(y for _, y in origins) + K.HAIKU_TILE_SIZE
    assert covered_x >= width and covered_y >= height
    xs = sorted({x for x, _ in origins})
    assert all(b - a <= K.HAIKU_TILE_STRIDE for a, b in zip(xs, xs[1:], strict=False))


def test_small_picture_is_one_tile():
    assert haiku_pack.tile_origins(200, 100) == [(0, 0)]


def test_render_group_enlarges_and_render_tile_keeps_its_size():
    image = np.zeros((400, 600, 3), dtype=np.uint8)
    members = [{"id": 1, "label": "icon", "bbox": [100.0, 100.0, 20.0, 20.0], "source": "c"}]
    group_picture = haiku_pack.render_group(image, members)
    x0, y0, x1, y1 = haiku_pack.window(members, K.HAIKU_GROUP_MARGIN, 600, 400)
    assert group_picture.shape[:2] == ((y1 - y0) * K.HAIKU_GROUP_SCALE, (x1 - x0) * K.HAIKU_GROUP_SCALE)
    tile = haiku_pack.render_tile(image, (0, 0), members)
    assert tile.shape[:2] == (min(400, K.HAIKU_TILE_SIZE), min(600, K.HAIKU_TILE_SIZE))


def test_pack_writes_groups_tiles_and_a_task_the_reply_is_checked_against(tmp_path: Path):
    picture = tmp_path / "shot.png"
    image = np.full((400, 600, 3), 90, dtype=np.uint8)
    import cv2

    cv2.imwrite(str(picture), image)
    item = _item(
        [_box("icon", 100, 100), _box("map_node_grass", 300, 200, source="rf_detr")],
        path=str(picture),
    )
    task = haiku_pack.pack("abc", item, image, "f" * 64, tmp_path / "out")
    folder = tmp_path / "out" / "abc"
    assert json.loads((folder / K.HAIKU_TASK_FILE).read_text(encoding="utf-8")) == task
    assert task["edit_version"] == 2 and task["image_sha256"] == "f" * 64
    assert task["reviewer"] == K.HAIKU_REVIEWERS["haiku"]
    sonnet = haiku_pack.pack("def", item, image, "f" * 64, tmp_path / "out", reviewer="sonnet")
    assert sonnet["reviewer"] == {"model": "claude-sonnet-5-5", "effort": "low"}
    for group in task["groups"]:
        assert (folder / group["file"]).is_file()
    for tile in task["tiles"]:
        assert (folder / tile["file"]).is_file()
    assert task["tile_count"] == len(task["tiles"])
    assert {c["id"] for c in task["candidates"]} == {1, 2}
    assert any(entry["label"] == "icon" for entry in task["classes"])


def _task() -> dict:
    return {
        "prompt_version": K.HAIKU_PROMPT_VERSION,
        "key": "abc",
        "edit_version": 2,
        "candidates": [{"id": 1}, {"id": 2}],
        "tile_count": 2,
    }


def _reply(**changes) -> dict:
    reply = {
        "prompt_version": K.HAIKU_PROMPT_VERSION,
        "key": "abc",
        "edit_version": 2,
        "verdicts": [
            {"id": 1, "verdict": "keep", "confidence": 0.9},
            {"id": 2, "verdict": "relabel", "label": "map_node_grass", "confidence": 0.6},
        ],
        "missed": [{"tile": 1, "x": 10.0, "y": 20.0, "label": "icon", "confidence": 0.8}],
    }
    reply.update(changes)
    return reply


def test_a_good_reply_is_checked_to_its_verdicts_and_missed_points():
    verdicts, missed = haiku_schema.check(_reply(), _task())
    assert [v["verdict"] for v in verdicts] == ["keep", "relabel"]
    assert missed[0]["label"] == "icon" and missed[0]["tile"] == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"edit_version": 3},  # the screenshot changed after the pack
        {"key": "other"},
        {"prompt_version": "old"},
        {"verdicts": [{"id": 1, "verdict": "keep", "confidence": 0.9}]},  # box 2 has no verdict
        {"verdicts": [{"id": 9, "verdict": "keep", "confidence": 0.9}, {"id": 1, "verdict": "keep", "confidence": 1}]},
        {"verdicts": [{"id": 1, "verdict": "keep", "confidence": 0.9}, {"id": 1, "verdict": "keep", "confidence": 1}]},
        {"verdicts": [{"id": 1, "verdict": "bless", "confidence": 0.9}, {"id": 2, "verdict": "keep", "confidence": 1}]},
        {"verdicts": [{"id": 1, "verdict": "keep", "confidence": 1.5}, {"id": 2, "verdict": "keep", "confidence": 1}]},
        {
            "verdicts": [
                {"id": 1, "verdict": "relabel", "label": "nope", "confidence": 0.5},
                {"id": 2, "verdict": "keep", "confidence": 1},
            ]
        },
        {
            "verdicts": [
                {"id": 1, "verdict": "keep", "label": "icon", "confidence": 0.5},
                {"id": 2, "verdict": "keep", "confidence": 1},
            ]
        },
        {"missed": [{"tile": 5, "x": 1, "y": 1, "label": "icon", "confidence": 0.5}]},  # no such tile
        {"missed": [{"tile": 0, "x": 1, "y": 1, "label": "nope", "confidence": 0.5}]},
        {"missed": [{"tile": 0, "x": "far", "y": 1, "label": "icon", "confidence": 0.5}]},
    ],
)
def test_a_bad_reply_is_refused_whole(changes):
    with pytest.raises(haiku_schema.BadReply):
        haiku_schema.check(_reply(**changes), _task())


def test_select_by_split_and_spread_through_the_list():
    items = [(f"k{i}", _item([], split="test" if i % 2 else "train")) for i in range(20)]
    assert [k for k, _ in haiku_pack.select(items, split="test", limit=2)] == ["k1", "k3"]
    assert [k for k, _ in haiku_pack.select(items, split="test", limit=2, spread=True)] == ["k5", "k15"]

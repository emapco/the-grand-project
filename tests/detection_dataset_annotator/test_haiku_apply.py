"""Haiku first review, step 3 (tools/detection_dataset_annotator/haiku_apply.py): replies become draft boxes in the
store, only while the screenshot is as packed, and never marked reviewed."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from grand_project.detect import constants as DK
from tools.detection_dataset_annotator import ReviewStore, haiku_apply, haiku_draw, haiku_pack, image_key
from tools.detection_dataset_annotator import constants as K


def _box(label: str, x: float, y: float, size: float = 38.7, source: str = "classical") -> dict:
    return {"label": label, "bbox": [x - size / 2, y - size / 2, size, size], "source": source}


def _task(item: dict, key: str) -> dict:
    """A packed task for a stored screenshot, without its pictures (apply reads only the record)."""
    return {
        "prompt_version": K.HAIKU_PROMPT_VERSION,
        "key": key,
        "edit_version": item["edit_version"],
        "image_size": [1920, 1080],
        "candidates": haiku_pack.candidates(item),
        "boxes": [dict(a) for a in item["annotations"]],
        "tiles": [{"tile": 0, "file": "tiles/t00.png", "origin": [0, 0]}, {"tile": 1, "origin": [400, 0]}],
        "tile_count": 2,
    }


def _reply(task: dict, verdicts: list[dict], missed: list[dict] | None = None) -> dict:
    return {
        "prompt_version": task["prompt_version"],
        "key": task["key"],
        "edit_version": task["edit_version"],
        "verdicts": verdicts,
        "missed": missed or [],
    }


@pytest.fixture
def stored(tmp_path: Path, review_store: ReviewStore) -> tuple[ReviewStore, str]:
    """One detected training screenshot with three boxes: a node, an icon, a tower."""
    path = tmp_path / "shot.png"
    path.write_bytes(b"x")
    review_store.add_images([path])
    key = image_key(path)
    boxes = [_box("map_node", 300, 300), _box("icon", 300, 260, 34.0), _box("map_node_grass", 900, 500)]
    review_store.record_detection(key, {"width": 1920, "height": 1080, "annotations": boxes}, force=False)
    review_store.claim_splits({key: "train"})
    return review_store, key


def _write(pack: Path, task: dict, reply: dict | str) -> None:
    folder = pack / task["key"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / K.HAIKU_TASK_FILE).write_text(json.dumps(task), encoding="utf-8")
    text = reply if isinstance(reply, str) else json.dumps(reply)
    (folder / K.HAIKU_REPLY_FILE).write_text(text, encoding="utf-8")


def test_point_box_is_the_class_fixed_size_box_at_the_point():
    x, y, w, h = haiku_apply.point_box("icon", 500.0, 400.0, [1920, 1080])
    assert (w, h) == (DK.RF_DETR_ICON_BOX, DK.RF_DETR_ICON_BOX)
    assert (x + w / 2, y + h / 2) == pytest.approx((500.0, 400.0))


def test_point_box_scales_with_a_1440p_screenshot():
    _, _, w, _ = haiku_apply.point_box("map_node_grass", 1000.0, 700.0, [2560, 1440])
    assert w == pytest.approx(DK.RF_DETR_MAP_BOX * 1440 / 1080, abs=0.02)


def test_a_hall_point_gives_no_box():
    assert haiku_apply.point_box("hall", 500.0, 400.0, [1920, 1080]) is None


def test_apply_reply_keeps_relabels_deletes_and_adds(stored):
    store, key = stored
    task = _task(store.item(key), key)
    verdicts = [
        {"id": 1, "verdict": "relabel", "label": "map_node_desert", "confidence": 0.9},
        {"id": 2, "verdict": "delete", "label": None, "confidence": 0.8},
        {"id": 3, "verdict": "keep", "label": None, "confidence": 0.9},
    ]
    missed = [
        {"tile": 1, "x": 200.0, "y": 600.0, "label": "map_node_water", "confidence": 0.5},  # 600, 600 on the picture
        {"tile": 0, "x": 900.0, "y": 500.0, "label": "map_node_grass", "confidence": 0.9},  # box 3 is there already
    ]
    boxes, record = haiku_apply.apply_reply(task, verdicts, missed)
    assert [b["label"] for b in boxes] == ["map_node_desert", "map_node_grass", "map_node_water"]
    assert boxes[0]["source"] == DK.RF_DETR_SOURCE_HAIKU
    assert boxes[1]["source"] == "classical"  # kept as it was
    assert boxes[2]["source"] == DK.RF_DETR_SOURCE_HAIKU_GUESS  # unsure: drawn dotted
    assert record["deleted"][0]["label"] == "icon"  # a person can bring it back
    assert (record["kept"], record["relabelled"], record["added"], record["duplicates"]) == (1, 1, 1, 1)


def test_main_applies_a_draft_and_backs_the_store_up(stored, tmp_path: Path):
    store, key = stored
    task = _task(store.item(key), key)
    verdicts = [{"id": i, "verdict": "keep", "confidence": 0.9} for i in (1, 3)]
    verdicts.append({"id": 2, "verdict": "delete", "confidence": 0.9})
    _write(tmp_path / "pack", task, _reply(task, verdicts))
    out = str(store.path.parent)
    assert haiku_apply.main([str(tmp_path / "pack"), "--output-dir", out]) == 0
    item = store.item(key)
    assert [b["label"] for b in item["annotations"]] == ["map_node", "map_node_grass"]
    assert not item["reviewed"]  # a draft: a person confirms it (user's rule)
    assert item[K.HAIKU_REVIEW_FIELD]["deleted"][0]["label"] == "icon"
    assert list(store.path.parent.glob("review_state.before-haiku-*.sqlite3"))
    # a second apply of the same reply changes nothing
    assert haiku_apply.main([str(tmp_path / "pack"), "--output-dir", out]) == 0
    assert [b["label"] for b in store.item(key)["annotations"]] == ["map_node", "map_node_grass"]


def test_a_screenshot_edited_since_the_pack_keeps_the_edit(stored, tmp_path: Path, capsys):
    store, key = stored
    item = store.item(key)
    task = _task(item, key)
    edited = [dict(a) for a in item["annotations"]][:1]
    assert store.save_review(key, item["edit_version"], annotations=edited)  # a person deletes two boxes meanwhile
    verdicts = [{"id": i, "verdict": "keep", "confidence": 0.9} for i in (1, 2, 3)]
    _write(tmp_path / "pack", task, _reply(task, verdicts))
    haiku_apply.main([str(tmp_path / "pack"), "--output-dir", str(store.path.parent)])
    assert len(store.item(key)["annotations"]) == 1
    assert K.HAIKU_REVIEW_FIELD not in store.item(key)
    assert "skipped (changed since packed)" in capsys.readouterr().out


def test_a_split_changed_since_the_pack_is_refused(stored, tmp_path: Path, capsys):
    store, key = stored
    task = _task(store.item(key), key)
    store.release_splits({key: "train"})
    store.claim_splits({key: "validation"})
    verdicts = [{"id": i, "verdict": "delete", "confidence": 0.9} for i in (1, 2, 3)]
    _write(tmp_path / "pack", task, _reply(task, verdicts))
    haiku_apply.main([str(tmp_path / "pack"), "--output-dir", str(store.path.parent)])
    assert len(store.item(key)["annotations"]) == 3


def test_a_bad_reply_is_skipped_and_the_store_left_alone(stored, tmp_path: Path, capsys):
    store, key = stored
    task = _task(store.item(key), key)
    _write(tmp_path / "pack", task, "{not json")
    haiku_apply.main([str(tmp_path / "pack"), "--output-dir", str(store.path.parent)])
    assert len(store.item(key)["annotations"]) == 3
    assert "skipped (bad reply)" in capsys.readouterr().out
    assert not list(store.path.parent.glob("review_state.before-haiku-*.sqlite3"))  # nothing to apply: no backup


def test_a_dry_run_changes_nothing(stored, tmp_path: Path, capsys):
    store, key = stored
    task = _task(store.item(key), key)
    verdicts = [{"id": i, "verdict": "delete", "confidence": 0.9} for i in (1, 2, 3)]
    _write(tmp_path / "pack", task, _reply(task, verdicts))
    haiku_apply.main([str(tmp_path / "pack"), "--output-dir", str(store.path.parent), "--dry-run"])
    assert len(store.item(key)["annotations"]) == 3
    assert "would apply" in capsys.readouterr().out


def test_a_dry_run_writes_a_picture_of_the_outcome(stored, tmp_path: Path):
    store, key = stored
    task = _task(store.item(key), key)
    shot = tmp_path / "real.png"
    cv2.imwrite(str(shot), np.zeros((1080, 1920, 3), dtype=np.uint8))
    task["path"] = str(shot)
    task["image_sha256"] = hashlib.sha256(shot.read_bytes()).hexdigest()
    verdicts = [{"id": i, "verdict": "delete", "confidence": 0.9} for i in (1, 2, 3)]
    _write(tmp_path / "pack", task, _reply(task, verdicts))
    haiku_apply.main([str(tmp_path / "pack"), "--output-dir", str(store.path.parent), "--dry-run"])
    picture = cv2.imread(str(tmp_path / "pack" / key / K.HAIKU_RESULT_FILE))
    assert picture.shape[:2] == (1080 * K.HAIKU_RESULT_SCALE, 1920 * K.HAIKU_RESULT_SCALE)
    assert picture.any()


def test_short_names_and_colours():
    assert haiku_draw.short_name("map_node_grass") == "grass"
    assert haiku_draw.short_name("icon_mapboss") == "i:mapboss"
    assert haiku_draw.colour("icon_mapboss") == haiku_draw.colour("icon")


def test_a_missed_node_moves_to_the_brightest_blob_in_reach_and_stays_without_one():
    blobs = (np.array([[505.0, 400.0], [510.0, 405.0], [900.0, 900.0]]), np.array([10.0, 30.0, 99.0]))
    assert haiku_apply.snap_to_base(500.0, 400.0, blobs, [1920, 1080]) == (510.0, 405.0)
    assert haiku_apply.snap_to_base(100.0, 100.0, blobs, [1920, 1080]) == (100.0, 100.0)
    assert haiku_apply.snap_to_base(500.0, 400.0, None, [1920, 1080]) == (500.0, 400.0)


@pytest.mark.parametrize(("confidence", "added"), [(0.5, 0), (0.9, 1)])
def test_an_unsure_missed_tower_is_held_back(stored, confidence, added):
    store, key = stored
    task = _task(store.item(key), key)
    verdicts = [{"id": i, "verdict": "keep", "label": None, "confidence": 0.9} for i in (1, 2, 3)]
    missed = [{"tile": 0, "x": 200.0, "y": 300.0, "label": "tower", "confidence": confidence}]
    _, record = haiku_apply.apply_reply(task, verdicts, missed)
    assert record["added"] == added and len(record["held_back"]) == 1 - added


def test_a_validation_task_is_applied_as_a_draft(stored, tmp_path: Path):
    store, key = stored
    store.release_splits({key: "train"})
    store.claim_splits({key: "validation"})
    task = {**_task(store.item(key), key), "split": "validation"}
    verdicts = [{"id": i, "verdict": "delete", "confidence": 0.9} for i in (1, 2, 3)]
    _write(tmp_path / "pack", task, _reply(task, verdicts))
    haiku_apply.main([str(tmp_path / "pack"), "--output-dir", str(store.path.parent)])
    assert store.item(key)["annotations"] == [] and not store.item(key)["reviewed"]


def test_a_recheck_applies_only_node_relabels_to_its_label_and_only_once(stored, tmp_path: Path, capsys):
    store, key = stored
    task = _task(store.item(key), key)
    verdicts = [
        {"id": 1, "verdict": "delete", "confidence": 0.9},  # never a recheck's to make
        {"id": 2, "verdict": "relabel", "label": "map_node", "confidence": 0.9},  # an icon: not a node
        {"id": 3, "verdict": "relabel", "label": "map_node", "confidence": 0.9},  # map_node_grass -> map_node
    ]
    _write(tmp_path / "pack", task, _reply(task, verdicts))
    args = [str(tmp_path / "pack"), "--output-dir", str(store.path.parent), "--only-relabel", "map_node"]
    haiku_apply.main([*args, "--record", K.HAIKU_BREACH_FIELD])
    item = store.item(key)
    assert [b["label"] for b in item["annotations"]] == ["map_node", "icon", "map_node"]
    assert item[K.HAIKU_BREACH_FIELD]["relabelled"] == 1 and K.HAIKU_REVIEW_FIELD not in item
    haiku_apply.main([*args, "--record", K.HAIKU_BREACH_FIELD])
    assert "reviewed by Haiku already" in capsys.readouterr().out


def test_a_recheck_needs_its_own_record_field(tmp_path: Path):
    with pytest.raises(SystemExit):
        haiku_apply.main([str(tmp_path), "--only-relabel", "map_node"])


def _applied(stored, tmp_path: Path) -> tuple:
    """A store whose screenshot holds a draft (one box relabelled, one deleted), and the apply's arguments."""
    store, key = stored
    task = {**_task(store.item(key), key), "reviewer": K.HAIKU_REVIEWERS["sonnet"]}
    verdicts = [
        {"id": 1, "verdict": "relabel", "label": "map_node_water", "confidence": 0.9},
        {"id": 2, "verdict": "delete", "confidence": 0.9},
        {"id": 3, "verdict": "keep", "confidence": 0.9},
    ]
    _write(tmp_path / "pack", task, _reply(task, verdicts))
    args = [str(tmp_path / "pack"), "--output-dir", str(store.path.parent)]
    haiku_apply.main(args)
    return store, key, task, args


def test_the_record_names_the_model_the_task_was_packed_for(stored, tmp_path: Path):
    store, key, _, _ = _applied(stored, tmp_path)
    record = store.item(key)[K.HAIKU_REVIEW_FIELD]
    assert record["model"] == "claude-sonnet-5-5" and record["effort"] == "low"


def test_undo_puts_the_packed_boxes_back_and_drops_the_records(stored, tmp_path: Path):
    store, key, task, args = _applied(stored, tmp_path)
    store.save_review(key, task["edit_version"], extra={K.HAIKU_BREACH_FIELD: {"relabelled": 0}})
    haiku_apply.main([*args, "--undo", "--dry-run"])
    assert K.HAIKU_REVIEW_FIELD in store.item(key)
    haiku_apply.main([*args, "--undo", "--keys", key])
    item = store.item(key)
    assert item["annotations"] == task["boxes"]
    assert K.HAIKU_REVIEW_FIELD not in item and K.HAIKU_BREACH_FIELD not in item
    assert list(store.path.parent.glob("review_state.before-haiku-undo-*.sqlite3"))


@pytest.mark.parametrize("change", ["reviewed", "edited"])
def test_undo_leaves_a_draft_a_person_touched(stored, tmp_path: Path, change: str):
    store, key, task, args = _applied(stored, tmp_path)
    boxes = store.item(key)["annotations"]
    if change == "reviewed":
        store.save_review(key, task["edit_version"], reviewed=True)
    else:
        store.save_review(key, task["edit_version"], annotations=boxes[:-1])
    before = store.item(key)
    haiku_apply.main([*args, "--undo"])
    assert store.item(key) == before

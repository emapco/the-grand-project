"""Map finder proposals for the Haiku review (tools/detection_dataset_annotator/haiku_finder.py), and what a verdict on
one does (haiku_apply)."""

from __future__ import annotations

import numpy as np
import pytest

from grand_project.detect import constants as DK
from tools.detection_dataset_annotator import constants as K
from tools.detection_dataset_annotator import haiku_apply, haiku_finder


def _box(number: int, label: str, x: float, y: float, size: float = 38.7) -> dict:
    return {"id": number, "index": number - 1, "label": label, "bbox": [x - size / 2, y - size / 2, size, size]}


def _hits(monkeypatch: pytest.MonkeyPatch, *hits: tuple[float, float, float]) -> None:
    points = np.array([[x, y] for x, y, _ in hits], int)
    probability = np.array([p for _, _, p in hits])
    monkeypatch.setattr(haiku_finder, "_map_hits", lambda img: (points, probability))


def test_only_hits_no_box_covers_are_proposed(monkeypatch: pytest.MonkeyPatch):
    have = [_box(1, "map_node_grass", 300, 300), _box(2, "icon", 600, 260, 34.0)]
    _hits(monkeypatch, (305, 302, 0.9), (600, 265, 0.8), (900, 500, 0.4), (1200, 500, 0.05))
    found = haiku_finder.proposals(np.zeros((1080, 1920, 3), np.uint8), have)
    assert [(c["id"], c["index"], c["source"]) for c in found] == [(3, None, K.HAIKU_FINDER_SOURCE)]
    x, y, w, h = found[0]["bbox"]
    assert (x + w / 2, y + h / 2) == pytest.approx((900, 500))
    assert w == pytest.approx(DK.RF_DETR_MAP_BOX)


def test_without_trained_models_there_are_no_proposals(monkeypatch: pytest.MonkeyPatch, capsys):
    def missing(img):
        raise RuntimeError("no maps model")

    monkeypatch.setattr(haiku_finder, "_map_hits", missing)
    assert haiku_finder.proposals(np.zeros((1080, 1920, 3), np.uint8), []) == []
    assert "no map finder proposals" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("verdict", "label", "expected"),
    [("keep", None, ["map_node"]), ("relabel", "map_node_desert", ["map_node_desert"]), ("delete", None, [])],
)
def test_a_verdict_on_a_proposal(verdict: str, label: str | None, expected: list[str]):
    proposal = {**_box(1, "map_node", 900, 500), "index": None, "source": K.HAIKU_FINDER_SOURCE}
    task = {
        "prompt_version": K.HAIKU_PROMPT_VERSION,
        "image_size": [1920, 1080],
        "candidates": [proposal],
        "boxes": [],
        "tiles": [{"tile": 0, "origin": [0, 0]}],
    }
    verdicts = [{"id": 1, "verdict": verdict, "label": label, "confidence": 0.9}]
    # a missed point on the same node must not add it twice
    missed = [{"tile": 0, "x": 902.0, "y": 501.0, "label": "map_node", "confidence": 0.9}] if expected else []
    boxes, record = haiku_apply.apply_reply(task, verdicts, missed)
    assert [b["label"] for b in boxes] == expected
    assert record["proposals_kept"] == len(expected)
    assert record["proposals_rejected"] == (verdict == "delete")
    assert record["deleted"] == [] and record["duplicates"] == len(missed)

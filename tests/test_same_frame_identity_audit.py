from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from same_frame_identity_audit import choose_alternative, selected_child_rank, target_match_score


def test_selected_child_rank_returns_rank_and_similarity() -> None:
    scores = [
        {"child_key": "class::other", "similarity": 0.81},
        {"child_key": "class::target", "similarity": 0.77},
    ]

    rank, similarity = selected_child_rank(scores, "class::target")

    assert rank == 2
    assert similarity == 0.77


def test_target_match_score_prefers_overlapping_target_box() -> None:
    target = [100.0, 100.0, 200.0, 240.0]
    overlap = [110.0, 110.0, 205.0, 245.0]
    far = [500.0, 100.0, 620.0, 240.0]

    assert target_match_score(target, overlap) > 0.5
    assert target_match_score(target, far) == 0.0


def test_choose_alternative_flags_stronger_same_frame_child_outside_target() -> None:
    target_box = {
        "bbox": [100.0, 100.0, 200.0, 240.0],
        "is_target_match": True,
        "selected_child_rank": 2,
        "selected_child_similarity": 0.64,
        "margin": 0.01,
        "det_conf": 0.8,
    }
    outside_box = {
        "bbox": [500.0, 100.0, 620.0, 240.0],
        "is_target_match": False,
        "selected_child_rank": 1,
        "selected_child_similarity": 0.72,
        "margin": 0.02,
        "det_conf": 0.7,
    }

    alternative = choose_alternative([target_box, outside_box], target_box, min_similarity=0.62, min_delta=0.03)

    assert alternative["bbox"] == outside_box["bbox"]

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from video_quality import bbox_target_quality, frame_quality, visual_quality_score


def test_frame_quality_rejects_flat_gray_frame() -> None:
    frame = np.full((120, 160, 3), 128, dtype=np.uint8)

    quality = frame_quality(frame)

    assert not quality.decode_valid
    assert visual_quality_score(quality) == 0.0


def test_frame_quality_accepts_textured_color_frame() -> None:
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[:, :80] = (20, 110, 210)
    frame[:, 80:] = (210, 60, 30)
    cv2.circle(frame, (80, 60), 32, (40, 230, 80), -1)
    cv2.line(frame, (0, 0), (159, 119), (255, 255, 255), 3)

    quality = frame_quality(frame)

    assert quality.decode_valid
    assert visual_quality_score(quality) > 0.25


def test_bbox_target_quality_penalizes_tiny_edge_target() -> None:
    quality = bbox_target_quality((2.0, 40.0, 28.0, 95.0), 1920, 1080)

    assert quality.score < 0.35
    assert "target_too_small" in quality.reasons
    assert "target_near_edge" in quality.reasons


def test_bbox_target_quality_accepts_visible_child_sized_target() -> None:
    quality = bbox_target_quality((760.0, 280.0, 910.0, 560.0), 1920, 1080)

    assert quality.score > 0.55
    assert quality.reasons == ()

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analyze_moments import load_windows_by_video, normalize_time_windows


def test_normalize_time_windows_clamps_and_sorts() -> None:
    windows = [(120.0, 180.0), (-10.0, 20.0), (500.0, 700.0)]

    normalized = normalize_time_windows(windows, duration=600.0, max_seconds=None)

    assert normalized == [(0.0, 20.0), (120.0, 180.0), (500.0, 600.0)]


def test_normalize_time_windows_respects_debug_max_seconds() -> None:
    windows = [(20.0, 80.0), (90.0, 140.0)]

    normalized = normalize_time_windows(windows, duration=600.0, max_seconds=100.0)

    assert normalized == [(20.0, 80.0), (90.0, 100.0)]


def test_load_windows_by_video_matches_by_video_name(tmp_path: Path) -> None:
    video = tmp_path / "D01_20260601093327.mp4"
    data = {
        "videos": [
            {
                "video_name": video.name,
                "windows": [
                    {"start": 12.5, "end": 45.0},
                    {"start_sec": 60.0, "end_sec": 90.0},
                ],
            }
        ]
    }
    windows_json = tmp_path / "active_windows.json"
    windows_json.write_text(json.dumps(data), encoding="utf-8")

    windows = load_windows_by_video(windows_json, [video])

    assert windows == {video: [(12.5, 45.0), (60.0, 90.0)]}

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np


@dataclass(frozen=True)
class FrameQuality:
    gray_mean: float
    gray_std: float
    saturation: float
    edge_density: float
    decode_valid: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "frame_gray_mean": round(self.gray_mean, 4),
            "frame_gray_std": round(self.gray_std, 4),
            "frame_saturation": round(self.saturation, 4),
            "frame_edge_density": round(self.edge_density, 6),
            "decode_valid": bool(self.decode_valid),
        }


@dataclass(frozen=True)
class TargetQuality:
    score: float
    visible_ratio: float
    area_ratio: float
    height_ratio: float
    center_margin: float
    reasons: tuple[str, ...]


def is_ascii_path(path: Path) -> bool:
    try:
        str(path).encode("ascii")
    except UnicodeEncodeError:
        return False
    return True


def frame_quality(frame: np.ndarray) -> FrameQuality:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    edges = cv2.Canny(gray, 50, 150)
    gray_mean = float(gray.mean())
    gray_std = float(gray.std())
    saturation = float(hsv[:, :, 1].mean())
    edge_density = float((edges > 0).mean())
    decode_valid = gray_std >= 14.0 and saturation >= 6.0 and edge_density >= 0.006
    return FrameQuality(
        gray_mean=gray_mean,
        gray_std=gray_std,
        saturation=saturation,
        edge_density=edge_density,
        decode_valid=decode_valid,
    )


def visual_quality_score(quality: FrameQuality) -> float:
    if not quality.decode_valid:
        return 0.0
    std_score = min(1.0, max(0.0, (quality.gray_std - 12.0) / 42.0))
    sat_score = min(1.0, max(0.0, (quality.saturation - 5.0) / 45.0))
    edge_score = min(1.0, max(0.0, (quality.edge_density - 0.004) / 0.035))
    return float(0.45 * std_score + 0.35 * sat_score + 0.20 * edge_score)


def bbox_target_quality(
    bbox: tuple[float, float, float, float],
    frame_width: int,
    frame_height: int,
    crop_quality: FrameQuality | None = None,
) -> TargetQuality:
    x1, y1, x2, y2 = bbox
    box_w = max(0.0, x2 - x1)
    box_h = max(0.0, y2 - y1)
    frame_area = max(1.0, float(frame_width * frame_height))
    area_ratio = (box_w * box_h) / frame_area
    height_ratio = box_h / max(1.0, float(frame_height))
    clipped_x1 = min(max(0.0, x1), float(frame_width))
    clipped_y1 = min(max(0.0, y1), float(frame_height))
    clipped_x2 = min(max(0.0, x2), float(frame_width))
    clipped_y2 = min(max(0.0, y2), float(frame_height))
    clipped_area = max(0.0, clipped_x2 - clipped_x1) * max(0.0, clipped_y2 - clipped_y1)
    visible_ratio = clipped_area / max(1.0, box_w * box_h)

    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    margin_x = min(cx, frame_width - cx) / max(1.0, frame_width / 2.0)
    margin_y = min(cy, frame_height - cy) / max(1.0, frame_height / 2.0)
    center_margin = max(0.0, min(1.0, min(margin_x, margin_y)))

    reasons: list[str] = []
    if visible_ratio < 0.92:
        reasons.append("bbox_clipped")
    if area_ratio < 0.006:
        reasons.append("target_too_small")
    if height_ratio < 0.12:
        reasons.append("target_too_short")
    if center_margin < 0.08:
        reasons.append("target_near_edge")
    if crop_quality is not None and not crop_quality.decode_valid:
        reasons.append("target_crop_low_quality")

    size_score = min(1.0, max(0.0, (height_ratio - 0.10) / 0.16))
    area_score = min(1.0, max(0.0, (area_ratio - 0.004) / 0.020))
    crop_score = visual_quality_score(crop_quality) if crop_quality is not None else 0.75
    score = (
        0.28 * visible_ratio
        + 0.25 * size_score
        + 0.17 * area_score
        + 0.15 * center_margin
        + 0.15 * crop_score
    )
    if reasons:
        score *= 0.55 if "target_crop_low_quality" in reasons else 0.75
    return TargetQuality(
        score=float(max(0.0, min(1.0, score))),
        visible_ratio=float(visible_ratio),
        area_ratio=float(area_ratio),
        height_ratio=float(height_ratio),
        center_margin=float(center_margin),
        reasons=tuple(reasons),
    )


def crop_bbox(frame: np.ndarray, bbox: tuple[float, float, float, float], pad_ratio: float = 0.0) -> np.ndarray | None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    x1 -= bw * pad_ratio
    x2 += bw * pad_ratio
    y1 -= bh * pad_ratio
    y2 += bh * pad_ratio
    x1 = max(0, int(round(x1)))
    y1 = max(0, int(round(y1)))
    x2 = min(w, int(round(x2)))
    y2 = min(h, int(round(y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


class SafeVideoPath:
    def __init__(self, video_path: Path) -> None:
        self.original = Path(video_path)
        self.safe_path = self.original
        self._tmp_dir: Path | None = None

    def __enter__(self) -> Path:
        if is_ascii_path(self.original):
            return self.original
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="koi_video_"))
        safe_name = f"source{self.original.suffix.lower() or '.mp4'}"
        self.safe_path = self._tmp_dir / safe_name
        try:
            self.safe_path.hardlink_to(self.original)
        except OSError:
            shutil.copyfile(self.original, self.safe_path)
        return self.safe_path

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._tmp_dir is not None:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)


class AccurateFrameReader:
    def __init__(self, video_path: Path) -> None:
        self.video_path = Path(video_path)
        self.ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        self._safe_ctx: SafeVideoPath | None = None
        self.safe_path: Path | None = None
        self.width = 0
        self.height = 0

    def __enter__(self) -> "AccurateFrameReader":
        self._safe_ctx = SafeVideoPath(self.video_path)
        self.safe_path = self._safe_ctx.__enter__()
        cap = cv2.VideoCapture(str(self.safe_path))
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        cap.release()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._safe_ctx is not None:
            self._safe_ctx.__exit__(exc_type, exc, tb)

    def read(self, time_sec: float) -> np.ndarray | None:
        assert self.safe_path is not None
        cmd = [
            self.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(self.safe_path),
            "-ss",
            f"{max(0.0, time_sec):.3f}",
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "pipe:1",
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, timeout=30)
        except subprocess.TimeoutExpired:
            return None
        if result.returncode != 0 or not result.stdout:
            return None
        data = np.frombuffer(result.stdout, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    def read_valid_near(
        self,
        time_sec: float,
        offsets: tuple[float, ...] = (0.0, -0.8, 0.8, -1.6, 1.6, -2.5, 2.5),
    ) -> tuple[np.ndarray | None, float, FrameQuality | None]:
        segment_result = self.read_valid_in_window(time_sec)
        if segment_result[0] is not None and segment_result[2] is not None and segment_result[2].decode_valid:
            return segment_result

        best_frame: np.ndarray | None = None
        best_time = max(0.0, time_sec)
        best_quality: FrameQuality | None = None
        for offset in offsets:
            candidate_time = max(0.0, time_sec + offset)
            frame = self.read(candidate_time)
            if frame is None:
                continue
            quality = frame_quality(frame)
            if quality.decode_valid:
                return frame, candidate_time, quality
            if best_quality is None or quality.gray_std + quality.saturation > best_quality.gray_std + best_quality.saturation:
                best_frame = frame
                best_time = candidate_time
                best_quality = quality
        return best_frame, best_time, best_quality

    def read_valid_in_window(
        self,
        time_sec: float,
        duration: float = 8.0,
        sample_fps: float = 0.5,
    ) -> tuple[np.ndarray | None, float, FrameQuality | None]:
        assert self.safe_path is not None
        if self.width <= 0 or self.height <= 0:
            return None, max(0.0, time_sec), None
        frame_size = self.width * self.height * 3
        start_time = max(0.0, time_sec)
        cmd = [
            self.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start_time:.3f}",
            "-i",
            str(self.safe_path),
            "-t",
            f"{max(0.1, duration):.3f}",
            "-vf",
            f"fps={sample_fps}",
            "-pix_fmt",
            "bgr24",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        result = subprocess.run(cmd, capture_output=True, timeout=30)
        if result.returncode != 0 or not result.stdout:
            return None, start_time, None
        best_frame: np.ndarray | None = None
        best_time = start_time
        best_quality: FrameQuality | None = None
        total_frames = len(result.stdout) // frame_size
        for index in range(total_frames):
            raw = result.stdout[index * frame_size : (index + 1) * frame_size]
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3)).copy()
            frame_time = start_time + index / max(0.001, sample_fps)
            quality = frame_quality(frame)
            if quality.decode_valid:
                return frame, frame_time, quality
            if best_quality is None or quality.gray_std + quality.saturation > best_quality.gray_std + best_quality.saturation:
                best_frame = frame
                best_time = frame_time
                best_quality = quality
        return best_frame, best_time, best_quality


def cut_accurate_clip(
    video_path: Path,
    start: float,
    end: float,
    output_path: Path,
    highlight_bbox: list[float] | None = None,
) -> tuple[bool, str]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.1, end - start)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with SafeVideoPath(video_path) as safe_path:
        video_args: list[str] = []
        if highlight_bbox:
            x1, y1, x2, y2 = [max(0, int(round(v))) for v in highlight_bbox]
            video_args.extend(
                [
                    "-vf",
                    f"drawbox=x={x1}:y={y1}:w={max(1, x2 - x1)}:h={max(1, y2 - y1)}:color=lime@0.95:t=6",
                ]
            )
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(safe_path),
            "-ss",
            f"{max(0.0, start):.3f}",
            "-t",
            f"{duration:.3f}",
            *video_args,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-c:a",
            "aac",
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            str(output_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    ok = result.returncode == 0 and output_path.exists() and output_path.stat().st_size > 0
    return ok, result.stderr.strip()


def normalized_motion(points: list[tuple[float, float]], frame_diag: float) -> tuple[float, float]:
    if len(points) < 2:
        return 0.0, 0.0
    steps = [math.dist(points[i - 1], points[i]) / max(1.0, frame_diag) for i in range(1, len(points))]
    median_step = float(np.median(steps))
    p90_step = float(np.percentile(steps, 90))
    # Penalize implausible jumps: they usually mean tracking drift, not a good moment.
    jump_penalty = max(0.0, min(1.0, (p90_step - 0.10) / 0.25))
    motion_score = min(1.0, float(sum(steps)) / 0.55) * (1.0 - 0.75 * jump_penalty)
    return motion_score, jump_penalty

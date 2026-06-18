from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np
from ultralytics import YOLO

from video_quality import (
    AccurateFrameReader,
    SafeVideoPath,
    bbox_target_quality,
    crop_bbox,
    cut_accurate_clip,
    frame_quality,
    normalized_motion,
    visual_quality_score,
)


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
DEVELOPMENT_DIMENSIONS = {
    "D1": "感觉与动作",
    "D2": "认知",
    "D3": "言语",
    "D4": "情绪",
    "D5": "社会性",
    "D6": "生活自理",
}


@dataclass
class Detection:
    t: float
    frame_index: int
    bbox: tuple[float, float, float, float]
    conf: float
    center: tuple[float, float]
    area_ratio: float
    sharpness: float
    visual_quality: float
    target_quality: float
    decode_valid: bool
    reject_reasons: list[str]
    appearance: list[float]


@dataclass
class Track:
    track_id: int
    detections: list[Detection] = field(default_factory=list)
    source_track_ids: list[int] = field(default_factory=list)

    def add(self, det: Detection) -> None:
        self.detections.append(det)

    def finalize_sources(self) -> None:
        if not self.source_track_ids:
            self.source_track_ids = [int(self.track_id)]

    @property
    def duration(self) -> float:
        if len(self.detections) < 2:
            return 0.0
        return self.detections[-1].t - self.detections[0].t

    @property
    def first_seen(self) -> float:
        return self.detections[0].t if self.detections else 0.0

    @property
    def last_seen(self) -> float:
        return self.detections[-1].t if self.detections else 0.0

    @property
    def avg_conf(self) -> float:
        return float(np.mean([d.conf for d in self.detections])) if self.detections else 0.0

    @property
    def avg_sharpness(self) -> float:
        return float(np.mean([d.sharpness for d in self.detections])) if self.detections else 0.0

    def movement_px(self, start: float | None = None, end: float | None = None) -> float:
        points = [
            d.center
            for d in self.detections
            if (start is None or d.t >= start) and (end is None or d.t <= end)
        ]
        if len(points) < 2:
            return 0.0
        return float(
            sum(math.dist(points[i - 1], points[i]) for i in range(1, len(points)))
        )

    def detections_in(self, start: float, end: float) -> list[Detection]:
        return [d for d in self.detections if start <= d.t <= end]


def find_videos(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    return sorted(
        p
        for p in input_path.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )


def video_info(video_path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    duration = frames / fps if fps else 0.0
    return {
        "fps": fps,
        "frames": frames,
        "width": width,
        "height": height,
        "duration_sec": duration,
    }


def crop_appearance(frame: np.ndarray, bbox: tuple[float, float, float, float]) -> list[float]:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return [0.0] * 24
    crop = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [8, 3], [0, 180, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return [float(x) for x in hist]


def crop_sharpness(frame: np.ndarray, bbox: tuple[float, float, float, float]) -> float:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def draw_thumbnail(
    frame: np.ndarray,
    bbox: tuple[float, float, float, float],
    label: str,
    output_path: Path,
) -> None:
    image = frame.copy()
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cv2.rectangle(image, (x1, y1), (x2, y2), (38, 180, 110), 3)
    cv2.putText(
        image,
        label,
        (max(0, x1), max(24, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (38, 180, 110),
        2,
        cv2.LINE_AA,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)


def extract_frame(video_path: Path, time_sec: float) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, time_sec) * 1000)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def cut_clip(
    video_path: Path,
    start: float,
    end: float,
    output_path: Path,
    highlight_bbox: list[float] | None = None,
) -> bool:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    duration = max(0.1, end - start)
    video_args: list[str]
    if highlight_bbox:
        x1, y1, x2, y2 = [max(0, int(round(v))) for v in highlight_bbox]
        box_w = max(1, x2 - x1)
        box_h = max(1, y2 - y1)
        video_args = [
            "-vf",
            f"drawbox=x={x1}:y={y1}:w={box_w}:h={box_h}:color=lime@0.95:t=6",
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
        ]
    else:
        video_args = ["-c", "copy"]
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(video_path),
        "-t",
        f"{duration:.3f}",
        *video_args,
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0 and output_path.exists()


def iter_sampled_frame_batches_ffmpeg(
    video_path: Path,
    info: dict[str, Any],
    sample_fps: float,
    max_seconds: float | None,
    batch_size: int,
    windows: list[tuple[float, float]] | None = None,
) -> Iterator[list[tuple[int, float, np.ndarray]]]:
    width = int(info["width"] or 0)
    height = int(info["height"] or 0)
    source_fps = float(info["fps"] or 25.0)
    duration = float(info.get("duration_sec") or 0.0)
    if width <= 0 or height <= 0:
        return

    frame_size = width * height * 3
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    if windows:
        decode_windows = normalize_time_windows(windows, duration=duration, max_seconds=max_seconds)
    else:
        end = min(duration, max_seconds) if max_seconds and duration else (max_seconds or duration)
        decode_windows = [(0.0, float(end))] if end else [(0.0, duration)]

    with SafeVideoPath(video_path) as safe_video_path:
        for window_start, window_end in decode_windows:
            window_duration = max(0.0, window_end - window_start)
            if window_duration <= 0:
                continue
            hwaccel_options = ([],) if windows else (["-hwaccel", "cuda"], [])
            for hwaccel_args in hwaccel_options:
                cmd = [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    *hwaccel_args,
                    "-ss",
                    f"{window_start:.3f}",
                    "-i",
                    str(safe_video_path),
                    "-t",
                    f"{window_duration:.3f}",
                    "-vf",
                    f"fps={sample_fps}",
                    "-pix_fmt",
                    "bgr24",
                    "-f",
                    "rawvideo",
                    "pipe:1",
                ]
                proc: subprocess.Popen[bytes] | None = None
                yielded = False
                try:
                    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    assert proc.stdout is not None
                    sample_index = 0
                    batch: list[tuple[int, float, np.ndarray]] = []
                    while True:
                        raw = proc.stdout.read(frame_size)
                        if len(raw) != frame_size:
                            break
                        t = window_start + (sample_index / sample_fps)
                        frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
                        batch.append((int(round(t * source_fps)), t, frame))
                        sample_index += 1
                        if len(batch) >= batch_size:
                            yielded = True
                            yield batch
                            batch = []
                    if batch:
                        yielded = True
                        yield batch
                    proc.stdout.close()
                    proc.wait(timeout=10)
                except Exception:
                    if proc is not None:
                        proc.kill()
                if yielded:
                    break


def normalize_time_windows(
    windows: list[tuple[float, float]],
    duration: float,
    max_seconds: float | None = None,
) -> list[tuple[float, float]]:
    normalized: list[tuple[float, float]] = []
    hard_end = min(duration, max_seconds) if max_seconds and duration else (max_seconds or duration)
    for start, end in sorted(windows):
        start = max(0.0, float(start))
        end = max(start, float(end))
        if hard_end:
            if start >= hard_end:
                continue
            end = min(end, hard_end)
        if duration:
            if start >= duration:
                continue
            end = min(end, duration)
        if end > start:
            normalized.append((start, end))
    return normalized


def load_windows_by_video(windows_json: Path | None, videos: list[Path]) -> dict[Path, list[tuple[float, float]]]:
    if windows_json is None:
        return {}
    data = json.loads(windows_json.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("videos"), list):
        entries = data["videos"]
    elif isinstance(data, dict):
        entries = [{"video": key, "windows": value} for key, value in data.items()]
    elif isinstance(data, list):
        entries = data
    else:
        raise ValueError(f"Unsupported windows JSON format: {windows_json}")

    known: dict[str, Path] = {}
    for video in videos:
        known[str(video)] = video
        known[str(video.resolve())] = video
        known[video.name] = video
        known[video.stem] = video

    windows_by_video: dict[Path, list[tuple[float, float]]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        key = str(entry.get("video") or entry.get("video_name") or entry.get("name") or "")
        video = known.get(key) or known.get(Path(key).name) or known.get(Path(key).stem)
        if video is None:
            continue
        parsed: list[tuple[float, float]] = []
        for item in entry.get("windows", []):
            if isinstance(item, dict):
                start = item.get("start", item.get("start_sec"))
                end = item.get("end", item.get("end_sec"))
            else:
                start, end = item[:2]
            if start is not None and end is not None:
                parsed.append((float(start), float(end)))
        windows_by_video[video] = parsed
    return windows_by_video


def assign_detection_to_track(
    det: Detection,
    tracks: dict[int, Track],
    active_track_ids: list[int],
    frame_diag: float,
    max_gap_sec: float,
) -> int | None:
    best_track_id: int | None = None
    best_score = -1.0
    det_app = np.array(det.appearance, dtype=np.float32)
    for track_id in active_track_ids:
        track = tracks[track_id]
        if not track.detections:
            continue
        last = track.detections[-1]
        gap = det.t - last.t
        if gap < 0 or gap > max_gap_sec:
            continue
        distance = math.dist(det.center, last.center)
        distance_norm = distance / max(1.0, frame_diag)
        if distance_norm > 0.14:
            continue
        app_sim = cosine_similarity(np.array(last.appearance, dtype=np.float32), det_app)
        score = (0.60 * (1.0 - min(1.0, distance_norm / 0.14))) + (0.30 * max(0.0, app_sim)) + (0.10 * (1.0 - gap / max_gap_sec))
        if score > best_score:
            best_track_id = track_id
            best_score = score
    return best_track_id


def detect_tracks(
    video_path: Path,
    model: YOLO,
    sample_fps: float,
    conf: float,
    imgsz: int,
    max_seconds: float | None,
    max_height_ratio: float,
    max_area_ratio: float,
    device: str | None,
    yolo_batch: int,
    windows: list[tuple[float, float]] | None = None,
) -> tuple[dict[int, Track], dict[str, Any]]:
    info = video_info(video_path)
    tracks: dict[int, Track] = {}
    active_track_ids: list[int] = []
    next_track_id = 1
    processed = 0
    invalid_decode_frames = 0
    low_quality_targets = 0
    frame_diag = math.hypot(info["width"], info["height"]) or 1.0
    decode_windows = normalize_time_windows(
        windows or [],
        duration=float(info.get("duration_sec") or 0.0),
        max_seconds=max_seconds,
    )
    frame_batches = iter_sampled_frame_batches_ffmpeg(
        video_path,
        info,
        sample_fps,
        max_seconds,
        yolo_batch,
        windows=decode_windows or None,
    )
    for batch in frame_batches:
        images = [frame for _, _, frame in batch]
        results = model.predict(
            images,
            classes=[0],
            conf=conf,
            imgsz=imgsz,
            device=device,
            batch=len(images),
            verbose=False,
        )
        for (frame_index, t, frame), result in zip(batch, results):
            detections: list[Detection] = []
            whole_frame_quality = frame_quality(frame)
            if not whole_frame_quality.decode_valid:
                invalid_decode_frames += 1
                processed += 1
                continue
            active_track_ids = [
                track_id
                for track_id in active_track_ids
                if tracks[track_id].detections and t - tracks[track_id].detections[-1].t <= 3.0
            ]
            if result.boxes is None:
                processed += 1
                continue
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            height, width = frame.shape[:2]
            frame_area = float(width * height)
            for bbox_arr, det_conf in zip(boxes, confs):
                bbox = tuple(float(v) for v in bbox_arr)
                x1, y1, x2, y2 = bbox
                height_ratio = max(0.0, (y2 - y1) / float(height))
                area_ratio = max(0.0, (x2 - x1) * (y2 - y1) / frame_area)
                crop = crop_bbox(frame, bbox, pad_ratio=0.02)
                crop_quality = frame_quality(crop) if crop is not None else None
                target_quality = bbox_target_quality(bbox, width, height, crop_quality)
                if (
                    area_ratio < 0.001
                    or area_ratio > max_area_ratio
                    or height_ratio > max_height_ratio
                ):
                    continue
                if target_quality.score < 0.26 or "target_crop_low_quality" in target_quality.reasons:
                    low_quality_targets += 1
                    continue
                det = Detection(
                    t=t,
                    frame_index=frame_index,
                    bbox=bbox,
                    conf=float(det_conf),
                    center=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                    area_ratio=float(area_ratio),
                    sharpness=crop_sharpness(frame, bbox),
                    visual_quality=visual_quality_score(whole_frame_quality),
                    target_quality=target_quality.score,
                    decode_valid=whole_frame_quality.decode_valid,
                    reject_reasons=list(target_quality.reasons),
                    appearance=crop_appearance(frame, bbox),
                )
                detections.append(det)
            for det in sorted(detections, key=lambda d: d.conf, reverse=True):
                track_id = assign_detection_to_track(det, tracks, active_track_ids, frame_diag, max_gap_sec=3.0)
                if track_id is None:
                    track_id = next_track_id
                    tracks[track_id] = Track(track_id)
                    next_track_id += 1
                tracks[track_id].add(det)
                if track_id not in active_track_ids:
                    active_track_ids.append(track_id)
            processed += 1

    info["sample_fps"] = sample_fps
    info["processed_frames"] = processed
    info["invalid_decode_frames"] = invalid_decode_frames
    info["decode_valid_ratio"] = round(float((processed - invalid_decode_frames) / max(1, processed)), 4)
    info["low_quality_targets_filtered"] = low_quality_targets
    info["tracking_mode"] = "batched_predict_light_reid"
    info["yolo_batch"] = yolo_batch
    info["decode_windows"] = [
        {"start_sec": round(start, 3), "end_sec": round(end, 3)}
        for start, end in decode_windows
    ]
    info["child_filter"] = {
        "max_height_ratio": max_height_ratio,
        "max_area_ratio": max_area_ratio,
    }
    return tracks, info


def mean_appearance(track: Track) -> np.ndarray:
    if not track.detections:
        return np.zeros(24, dtype=np.float32)
    return np.array([d.appearance for d in track.detections], dtype=np.float32).mean(axis=0)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-9:
        return 0.0
    return float(np.dot(a, b) / denom)


def center_at_edge(track: Track, first: bool) -> tuple[float, float]:
    if not track.detections:
        return (0.0, 0.0)
    return track.detections[0].center if first else track.detections[-1].center


def tracks_overlap(a: Track, b: Track) -> bool:
    return max(a.first_seen, b.first_seen) < min(a.last_seen, b.last_seen)


def merge_child_tracks(
    tracks: dict[int, Track],
    frame_diag: float,
    max_gap_sec: float = 10.0,
) -> tuple[dict[int, Track], list[dict[str, Any]]]:
    """Merge fragmented detector tracks into anonymous child clusters.

    This is deliberately conservative: only non-overlapping tracks with similar
    color appearance and plausible spatial continuity are merged.
    """
    candidates = [t for t in tracks.values() if t.detections]
    for track in candidates:
        track.finalize_sources()

    ordered = sorted(candidates, key=lambda t: (t.first_seen, t.track_id))
    clusters: list[Track] = []
    merge_events: list[dict[str, Any]] = []

    for raw in ordered:
        raw_appearance = mean_appearance(raw)
        best_index: int | None = None
        best_score = 0.0
        best_gap = 0.0
        best_distance = 0.0

        for index, cluster in enumerate(clusters):
            if tracks_overlap(cluster, raw):
                continue
            if cluster.last_seen > raw.first_seen:
                continue
            gap = raw.first_seen - cluster.last_seen
            if gap < 0 or gap > max_gap_sec:
                continue
            similarity = cosine_similarity(mean_appearance(cluster), raw_appearance)
            distance = math.dist(center_at_edge(cluster, first=False), center_at_edge(raw, first=True))
            distance_norm = distance / max(1.0, frame_diag)
            if similarity < 0.78:
                continue
            if distance_norm > 0.23 and similarity < 0.90:
                continue
            score = (0.70 * similarity) + (0.20 * (1.0 - min(1.0, distance_norm))) + (0.10 * (1.0 - gap / max_gap_sec))
            if score > best_score:
                best_index = index
                best_score = score
                best_gap = gap
                best_distance = distance

        if best_index is None:
            cluster_id = len(clusters) + 1
            cluster = Track(track_id=cluster_id)
            cluster.detections = list(raw.detections)
            cluster.source_track_ids = list(raw.source_track_ids)
            clusters.append(cluster)
            continue

        cluster = clusters[best_index]
        before_sources = list(cluster.source_track_ids)
        cluster.detections.extend(raw.detections)
        cluster.detections.sort(key=lambda d: d.t)
        cluster.source_track_ids = sorted(set(cluster.source_track_ids + raw.source_track_ids))
        merge_events.append(
            {
                "person_cluster_id": int(cluster.track_id),
                "merged_source_track_ids": before_sources + raw.source_track_ids,
                "gap_sec": round(float(best_gap), 3),
                "edge_distance_px": round(float(best_distance), 2),
                "merge_score": round(float(best_score), 4),
            }
        )

    return {cluster.track_id: cluster for cluster in clusters}, merge_events


def nearby_count(
    track_id: int,
    detections: list[Detection],
    all_tracks: dict[int, Track],
    start: float,
    end: float,
    frame_diag: float,
) -> int:
    if not detections:
        return 0
    other_points: list[tuple[float, tuple[float, float]]] = []
    for other_id, other in all_tracks.items():
        if other_id == track_id:
            continue
        for det in other.detections_in(start, end):
            other_points.append((det.t, det.center))
    count = 0
    threshold = frame_diag * 0.08
    for det in detections:
        if any(abs(det.t - ot) <= 1.0 and math.dist(det.center, oc) <= threshold for ot, oc in other_points):
            count += 1
    return count


def social_context(
    track_id: int,
    detections: list[Detection],
    all_tracks: dict[int, Track],
    start: float,
    end: float,
    frame_diag: float,
) -> dict[str, Any]:
    if not detections:
        return {
            "nearby_ratio": 0.0,
            "nearby_unique_children": 0,
            "group_size_estimate": 1,
            "approach_events": 0,
        }

    near_threshold = frame_diag * 0.08
    mid_threshold = frame_diag * 0.16
    nearby_hits = 0
    nearby_ids: set[int] = set()
    midrange_ids: set[int] = set()
    approach_events = 0

    for other_id, other in all_tracks.items():
        if other_id == track_id:
            continue
        paired_distances: list[float] = []
        other_dets = other.detections_in(start, end)
        if not other_dets:
            continue
        for det in detections:
            nearest = min(
                (
                    math.dist(det.center, other_det.center)
                    for other_det in other_dets
                    if abs(det.t - other_det.t) <= 1.0
                ),
                default=None,
            )
            if nearest is None:
                continue
            paired_distances.append(nearest)
            if nearest <= near_threshold:
                nearby_hits += 1
                nearby_ids.add(int(other_id))
            elif nearest <= mid_threshold:
                midrange_ids.add(int(other_id))
        if len(paired_distances) >= 3 and paired_distances[-1] < paired_distances[0] * 0.72:
            approach_events += 1

    nearby_ratio = min(1.0, nearby_hits / max(1, len(detections)))
    return {
        "nearby_ratio": round(float(nearby_ratio), 4),
        "nearby_unique_children": len(nearby_ids),
        "midrange_unique_children": len(midrange_ids),
        "group_size_estimate": 1 + len(nearby_ids | midrange_ids),
        "approach_events": approach_events,
    }


def social_behavior_for_window(
    context: dict[str, Any],
    motion_norm: float,
    stability: float,
) -> tuple[str, str, list[str]]:
    nearby_ratio = float(context["nearby_ratio"])
    nearby_unique = int(context["nearby_unique_children"])
    midrange_unique = int(context["midrange_unique_children"])
    group_size = int(context["group_size_estimate"])
    approach_events = int(context["approach_events"])

    secondary: list[str] = []
    if nearby_unique >= 2 and nearby_ratio >= 0.35:
        label = "小组共同活动"
        description = "同一时间附近出现多名儿童，可能是共同游戏、围观或集体活动片段。"
        secondary = ["同伴互动", "群体参与"]
    elif nearby_ratio >= 0.38 and nearby_unique >= 1 and motion_norm >= 0.35:
        label = "同伴追随/轮流"
        description = "目标儿童与同伴保持近距离并伴随明显移动，可能包含追随、轮流或接续玩耍。"
        secondary = ["同伴互动", "动作协同"]
    elif nearby_ratio >= 0.22 and nearby_unique >= 1:
        label = "近距离同伴互动"
        description = "目标儿童与同伴持续近距离停留，适合作为社会性互动候选素材。"
        secondary = ["同伴互动"]
    elif approach_events > 0:
        label = "主动接近同伴"
        description = "目标儿童与他人距离明显缩短，可能是主动靠近、加入游戏或寻求互动。"
        secondary = ["主动接近"]
    elif midrange_unique >= 2:
        label = "同区群体游戏"
        description = "目标儿童处在多名同伴附近，但直接近距离接触较少，可能是同区游戏或围观。"
        secondary = ["群体参与", "同区活动"]
    elif midrange_unique >= 1 and stability >= 0.35:
        label = "平行游戏"
        description = "目标儿童与同伴处在同一区域但直接接触较少，可能对应托育常见平行游戏。"
        secondary = ["同区活动"]
    elif motion_norm >= 0.50:
        label = "独立探索"
        description = "目标儿童有明显移动或探索行为，当前窗口未发现稳定近距离同伴互动。"
        secondary = ["自主活动"]
    else:
        label = "安静观察/等待"
        description = "目标儿童动作较稳定，可能是在观察、等待或短暂停留，需要人工结合画面复核。"
        secondary = ["中性片段"]
    return label, description, secondary


def dimension_for_window(motion_norm: float, interaction_norm: float, stability: float) -> tuple[str, list[str], str]:
    secondary: list[str] = []
    if interaction_norm > 0.25:
        primary = "D5"
        text = "出现较明显同伴/老师近距离互动，可作为社会性发展候选素材。"
        if motion_norm > 0.4:
            secondary.append("D1")
    elif motion_norm > 0.45:
        primary = "D1"
        text = "出现较明显移动或动作变化，可作为感觉与动作发展候选素材。"
    elif stability > 0.5:
        primary = "D2"
        text = "个体在画面中持续稳定停留，可能对应专注观察或操作活动候选素材。"
    else:
        primary = "D4"
        text = "画面存在一定动作变化，情绪维度需要结合原声音频人工复核。"
    return primary, secondary[:2], text


def score_windows(
    video_path: Path,
    tracks: dict[int, Track],
    info: dict[str, Any],
    output_dir: Path,
    top_n: int,
    make_clips: bool,
    debug_candidates: bool = False,
) -> list[dict[str, Any]]:
    width, height = info["width"], info["height"]
    frame_diag = math.hypot(width, height) or 1.0
    duration = info["duration_sec"]
    moments: list[dict[str, Any]] = []
    window = 12.0
    step = 4.0
    min_decode_valid_ratio = 0.80
    min_target_quality = 0.52
    min_visual_quality = 0.45
    candidate_rows: list[dict[str, Any]] = []

    def add_candidate_row(
        track_id: int,
        start: float,
        end: float,
        score: float,
        social_label: str,
        reject_reasons: list[str],
        metrics: dict[str, Any],
    ) -> None:
        if not debug_candidates:
            return
        candidate_rows.append(
            {
                "video": str(video_path),
                "track_id": int(track_id),
                "person_cluster_id": f"C{int(track_id):03d}",
                "start_sec": round(start, 3),
                "end_sec": round(end, 3),
                "duration_sec": round(end - start, 3),
                "score": round(float(score), 4),
                "social_behavior": social_label,
                "status": "accepted" if not reject_reasons else "rejected",
                "reject_reasons": ";".join(reject_reasons),
                **metrics,
            }
        )

    for track_id, track in tracks.items():
        if len(track.detections) < 4 or track.duration < 4:
            continue
        start = max(0.0, track.first_seen)
        while start + 8.0 <= min(track.last_seen, duration):
            end = min(start + window, duration)
            dets = track.detections_in(start, end)
            if len(dets) < 4:
                start += step
                continue
            valid_dets = [det for det in dets if det.decode_valid]
            expected_samples = max(1.0, (end - start) * info["sample_fps"])
            decode_valid_ratio = len(valid_dets) / max(1, len(dets))
            coverage = min(1.0, len(valid_dets) / expected_samples)
            points = [det.center for det in valid_dets]
            motion_norm, jump_penalty = normalized_motion(points, frame_diag)
            visual_quality = float(np.mean([d.visual_quality for d in valid_dets])) if valid_dets else 0.0
            target_quality = float(np.mean([d.target_quality for d in valid_dets])) if valid_dets else 0.0
            clarity_raw = float(np.mean([d.sharpness for d in valid_dets])) if valid_dets else 0.0
            clarity = min(1.0, max(0.0, (clarity_raw - 80.0) / 620.0)) * visual_quality
            confidence = float(np.mean([d.conf for d in dets]))
            context = social_context(track_id, dets, tracks, start, end, frame_diag)
            interaction_norm = float(context["nearby_ratio"])
            nearby_unique = int(context["nearby_unique_children"])
            midrange_unique = int(context["midrange_unique_children"])
            approach_events = int(context["approach_events"])
            stability = min(1.0, coverage)
            interaction_quality = min(
                1.0,
                0.55 * interaction_norm
                + 0.18 * min(1.0, float(nearby_unique) / 2.0)
                + 0.17 * min(1.0, float(approach_events) / 2.0)
                + 0.10 * min(1.0, float(context["group_size_estimate"]) / 4.0),
            )
            interaction_evidence = min(
                1.0,
                0.42 * interaction_norm
                + 0.28 * min(1.0, float(approach_events) / 2.0)
                + 0.18 * min(1.0, float(nearby_unique) / 2.0)
                + 0.12 * min(1.0, motion_norm / 0.45),
            )
            meaningful_social = (
                approach_events > 0
                or (nearby_unique >= 1 and interaction_norm >= 0.42 and motion_norm >= 0.18)
                or (nearby_unique >= 2 and interaction_norm >= 0.55)
            )
            social_label, social_description, social_tags = social_behavior_for_window(
                context, motion_norm, stability
            )
            score = (
                0.16 * visual_quality
                + 0.24 * target_quality
                + 0.38 * interaction_evidence
                + 0.14 * min(1.0, motion_norm / 0.55)
                + 0.08 * stability
            )
            if social_label == "小组共同活动" and approach_events == 0:
                score *= 0.76
            elif social_label in {"同区群体游戏", "平行游戏"}:
                score *= 0.62
            if midrange_unique >= 3 and nearby_unique == 0:
                score *= 0.70
            candidate_metrics = {
                "decode_valid_ratio": round(float(decode_valid_ratio), 4),
                "coverage": round(float(coverage), 4),
                "visual_quality": round(float(visual_quality), 4),
                "target_quality": round(float(target_quality), 4),
                "motion_norm": round(float(motion_norm), 4),
                "interaction_norm": round(float(interaction_norm), 4),
                "interaction_evidence": round(float(interaction_evidence), 4),
                "nearby_unique_children": int(nearby_unique),
                "midrange_unique_children": int(midrange_unique),
                "group_size_estimate": int(context["group_size_estimate"]),
                "approach_events": int(approach_events),
                "jump_penalty": round(float(jump_penalty), 4),
                "confidence": round(float(confidence), 4),
                "clarity": round(float(clarity), 4),
                "detections": len(dets),
                "valid_detections": len(valid_dets),
            }
            reject_reasons: list[str] = []
            if decode_valid_ratio < min_decode_valid_ratio:
                reject_reasons.append("low_decode_valid_ratio")
            if coverage < 0.50:
                reject_reasons.append("low_valid_frame_coverage")
            if target_quality < min_target_quality:
                reject_reasons.append("low_target_quality")
            if visual_quality < min_visual_quality:
                reject_reasons.append("low_visual_quality")
            if jump_penalty > 0.45:
                reject_reasons.append("tracking_jump")
            if not meaningful_social:
                reject_reasons.append("weak_social_evidence")
            if reject_reasons:
                add_candidate_row(track_id, start, end, score, social_label, reject_reasons, candidate_metrics)
                start += step
                continue
            primary, secondary, description = dimension_for_window(
                motion_norm, interaction_norm, stability
            )
            if score < 0.82:
                add_candidate_row(track_id, start, end, score, social_label, ["score_below_threshold"], candidate_metrics)
                start += step
                continue
            add_candidate_row(track_id, start, end, score, social_label, [], candidate_metrics)
            mid_det = valid_dets[len(valid_dets) // 2]
            safe_name = f"{video_path.stem}_child{track_id:03d}_{int(start*1000):08d}"
            thumbnail_path = output_dir / "thumbnails" / f"{safe_name}.jpg"
            clip_path = output_dir / "clips" / f"{safe_name}.mp4"
            moments.append(
                {
                    "video": str(video_path),
                    "person_cluster_id": f"C{int(track_id):03d}",
                    "track_id": int(track_id),
                    "source_track_ids": track.source_track_ids,
                    "anonymous_child_id": f"{video_path.stem}#C{int(track_id):03d}",
                    "start_sec": round(start, 3),
                    "end_sec": round(end, 3),
                    "duration_sec": round(end - start, 3),
                    "score": round(float(score), 4),
                    "primary_dimension": primary,
                    "primary_dimension_name": DEVELOPMENT_DIMENSIONS[primary],
                    "secondary_dimensions": secondary,
                    "social_behavior": social_label,
                    "social_tags": social_tags,
                    "description": description,
                    "social_description": social_description,
                    "quality": {
                        "motion_norm": round(float(motion_norm), 4),
                        "interaction_norm": round(float(interaction_norm), 4),
                        "interaction_quality": round(float(interaction_quality), 4),
                        "interaction_evidence": round(float(interaction_evidence), 4),
                        "nearby_unique_children": int(context["nearby_unique_children"]),
                        "group_size_estimate": int(context["group_size_estimate"]),
                        "approach_events": int(context["approach_events"]),
                        "visual_quality": round(float(visual_quality), 4),
                        "target_quality": round(float(target_quality), 4),
                        "decode_valid_ratio": round(float(decode_valid_ratio), 4),
                        "jump_penalty": round(float(jump_penalty), 4),
                        "clarity": round(float(clarity), 4),
                        "confidence": round(float(confidence), 4),
                        "coverage": round(float(coverage), 4),
                    },
                    "thumbnail": str(thumbnail_path),
                    "clip": str(clip_path) if make_clips else "",
                    "target_time_sec": round(float(mid_det.t), 3),
                    "target_bbox": [round(float(v), 2) for v in mid_det.bbox],
                    "decode_valid_ratio": round(float(decode_valid_ratio), 4),
                    "target_quality": round(float(target_quality), 4),
                    "visual_quality": round(float(visual_quality), 4),
                    "interaction_quality": round(float(interaction_quality), 4),
                    "reject_reason": "",
                    "_mid_time": float(mid_det.t),
                    "_mid_bbox": [float(v) for v in mid_det.bbox],
                    "review_required": True,
                    "notes": "弱标签候选结果；真实发展标签需结合原声与老师人工复核。",
                }
            )
            start += step

    selected: list[dict[str, Any]] = []
    behavior_counts: dict[str, int] = {}
    child_counts: dict[str, int] = {}
    max_selected = min(top_n, 2)
    for moment in sorted(moments, key=lambda x: x["score"], reverse=True):
        behavior_key = str(moment.get("social_behavior", ""))
        child_key = str(moment.get("person_cluster_id", moment["track_id"]))
        behavior_limit = 2 if behavior_key in {"同伴追随/轮流", "主动接近同伴"} else 1
        if behavior_counts.get(behavior_key, 0) >= behavior_limit:
            continue
        if child_counts.get(child_key, 0) >= 1:
            continue
        overlap = False
        for chosen in selected:
            if moment["video"] != chosen["video"]:
                continue
            time_gap = abs(float(moment["start_sec"]) - float(chosen["start_sec"]))
            if moment["track_id"] != chosen["track_id"]:
                if time_gap < 34.0 and moment.get("social_behavior") == chosen.get("social_behavior"):
                    mx1, my1, mx2, my2 = [float(v) for v in moment["target_bbox"]]
                    cx1, cy1, cx2, cy2 = [float(v) for v in chosen["target_bbox"]]
                    md = math.dist(((mx1 + mx2) / 2.0, (my1 + my2) / 2.0), ((cx1 + cx2) / 2.0, (cy1 + cy2) / 2.0))
                    if md <= frame_diag * 0.16:
                        overlap = True
                        break
                continue
            if time_gap < 45.0:
                overlap = True
                break
            latest_start = max(moment["start_sec"], chosen["start_sec"])
            earliest_end = min(moment["end_sec"], chosen["end_sec"])
            if latest_start < earliest_end:
                overlap = True
                break
        if not overlap:
            selected.append(moment)
            behavior_counts[behavior_key] = behavior_counts.get(behavior_key, 0) + 1
            child_counts[child_key] = child_counts.get(child_key, 0) + 1
        if len(selected) >= max_selected:
            break

    with AccurateFrameReader(video_path) as frame_reader:
        for moment in selected:
            checkpoint_times = [
                max(0.0, float(moment["start_sec"]) + 1.0),
                (float(moment["start_sec"]) + float(moment["end_sec"])) / 2.0,
                max(0.0, float(moment["end_sec"]) - 1.0),
            ]
            checkpoint_qualities = []
            for checkpoint_time in checkpoint_times:
                _, _, checkpoint_quality = frame_reader.read_valid_near(checkpoint_time)
                checkpoint_qualities.append(checkpoint_quality)
            if any(quality is None or not quality.decode_valid for quality in checkpoint_qualities):
                moment["reject_reason"] = "clip_checkpoint_decode_invalid"
                moment["thumbnail"] = ""
                moment["clip"] = ""
                moment.pop("_mid_time", None)
                moment.pop("_mid_bbox", None)
                continue
            frame, actual_time, quality = frame_reader.read_valid_near(float(moment["_mid_time"]))
            thumbnail_path = Path(moment["thumbnail"])
            if frame is not None and quality is not None and quality.decode_valid:
                moment["target_time_sec"] = round(float(actual_time), 3)
                draw_thumbnail(
                    frame,
                    tuple(moment["_mid_bbox"]),
                    f"{moment['person_cluster_id']} {moment['social_behavior']}",
                    thumbnail_path,
                )
                moment["frame_gray_std"] = round(float(quality.gray_std), 4)
                moment["frame_saturation"] = round(float(quality.saturation), 4)
            else:
                moment["reject_reason"] = "thumbnail_decode_invalid"
                moment["thumbnail"] = ""
            if make_clips and moment["clip"]:
                clip_path = Path(moment["clip"])
                clip_created, clip_error = cut_accurate_clip(
                    video_path,
                    max(0.0, float(moment["start_sec"])),
                    float(moment["end_sec"]),
                    clip_path,
                    highlight_bbox=moment["_mid_bbox"],
                )
                if not clip_created:
                    moment["clip"] = ""
                    moment["reject_reason"] = ";".join(
                        item for item in [str(moment.get("reject_reason", "")), f"clip_failed:{clip_error[:120]}"] if item
                    )
            moment.pop("_mid_time", None)
            moment.pop("_mid_bbox", None)
    selected = [moment for moment in selected if moment.get("thumbnail")]
    if debug_candidates:
        write_candidate_diagnostics(candidate_rows, output_dir / "candidate_diagnostics.csv")
    return selected


def write_candidate_diagnostics(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "video",
        "track_id",
        "person_cluster_id",
        "start_sec",
        "end_sec",
        "duration_sec",
        "score",
        "social_behavior",
        "status",
        "reject_reasons",
        "decode_valid_ratio",
        "coverage",
        "visual_quality",
        "target_quality",
        "motion_norm",
        "interaction_norm",
        "interaction_evidence",
        "nearby_unique_children",
        "midrange_unique_children",
        "group_size_estimate",
        "approach_events",
        "jump_penalty",
        "confidence",
        "clarity",
        "detections",
        "valid_detections",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def track_summary(tracks: dict[int, Track]) -> list[dict[str, Any]]:
    rows = []
    for track_id, track in sorted(tracks.items()):
        if not track.detections:
            continue
        rows.append(
            {
                "track_id": int(track_id),
                "person_cluster_id": f"C{int(track_id):03d}",
                "source_track_ids": track.source_track_ids,
                "detections": len(track.detections),
                "first_seen_sec": round(track.first_seen, 3),
                "last_seen_sec": round(track.last_seen, 3),
                "duration_sec": round(track.duration, 3),
                "avg_conf": round(track.avg_conf, 4),
                "avg_sharpness": round(track.avg_sharpness, 2),
                "movement_px": round(track.movement_px(), 2),
            }
        )
    return rows


def write_csv(moments: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "video",
        "anonymous_child_id",
        "person_cluster_id",
        "track_id",
        "source_track_ids",
        "start_sec",
        "end_sec",
        "duration_sec",
        "score",
        "primary_dimension",
        "primary_dimension_name",
        "secondary_dimensions",
        "social_behavior",
        "social_tags",
        "description",
        "social_description",
        "thumbnail",
        "clip",
        "target_time_sec",
        "target_bbox",
        "decode_valid_ratio",
        "target_quality",
        "visual_quality",
        "interaction_quality",
        "frame_gray_std",
        "frame_saturation",
        "reject_reason",
        "review_required",
        "notes",
    ]
    with output_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in moments:
            writer.writerow({k: row.get(k, "") for k in fields})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze childcare surveillance videos.")
    parser.add_argument("--input", required=True, type=Path, help="Video file or folder.")
    parser.add_argument("--output", default=Path("outputs"), type=Path, help="Output folder.")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model path/name.")
    parser.add_argument("--sample-fps", default=2.0, type=float, help="Detection sampling FPS.")
    parser.add_argument("--conf", default=0.22, type=float, help="Person detection confidence.")
    parser.add_argument("--imgsz", default=640, type=int, help="YOLO inference image size.")
    parser.add_argument("--device", default="0", help="Ultralytics device, e.g. 0, 1, cuda:0 or cpu.")
    parser.add_argument("--yolo-batch", default=64, type=int, help="Batch size for fast detection mode.")
    parser.add_argument("--top-n", default=5, type=int, help="Moments per video.")
    parser.add_argument(
        "--max-height-ratio",
        default=0.34,
        type=float,
        help="Filter likely adults as primary subjects by bbox/frame height.",
    )
    parser.add_argument(
        "--max-area-ratio",
        default=0.038,
        type=float,
        help="Filter likely adults/near-camera subjects by bbox/frame area.",
    )
    parser.add_argument("--limit-videos", default=None, type=int, help="Limit number of videos.")
    parser.add_argument("--num-shards", default=1, type=int, help="Split videos across workers.")
    parser.add_argument("--shard-index", default=0, type=int, help="Current worker shard index.")
    parser.add_argument("--max-seconds", default=None, type=float, help="Debug limit per video.")
    parser.add_argument(
        "--windows-json",
        default=None,
        type=Path,
        help="Optional active windows JSON generated by tools/profile_video_activity.py.",
    )
    parser.add_argument(
        "--debug-candidates",
        action="store_true",
        help="Write candidate_diagnostics.csv with rejected window scores and reasons.",
    )
    parser.add_argument("--make-clips", action="store_true", help="Cut original-audio clips.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    videos = find_videos(args.input)
    if args.num_shards > 1:
        videos = [video for i, video in enumerate(videos) if i % args.num_shards == args.shard_index]
    if args.limit_videos:
        videos = videos[: args.limit_videos]
    if not videos:
        raise SystemExit(f"No videos found in {args.input}")
    windows_by_video = load_windows_by_video(args.windows_json, videos)

    model = YOLO(args.model)
    all_results: list[dict[str, Any]] = []
    all_moments: list[dict[str, Any]] = []
    for index, video_path in enumerate(videos, start=1):
        print(f"[{index}/{len(videos)}] analyzing {video_path}", flush=True)
        video_windows = windows_by_video.get(video_path)
        if args.windows_json and not video_windows:
            print(f"  no active windows found; skipping {video_path.name}", flush=True)
            continue
        tracks, info = detect_tracks(
            video_path=video_path,
            model=model,
            sample_fps=args.sample_fps,
            conf=args.conf,
            imgsz=args.imgsz,
            max_seconds=args.max_seconds,
            max_height_ratio=args.max_height_ratio,
            max_area_ratio=args.max_area_ratio,
            device=args.device,
            yolo_batch=args.yolo_batch,
            windows=video_windows,
        )
        raw_track_count = len(tracks)
        frame_diag = math.hypot(info["width"], info["height"]) or 1.0
        tracks, merge_events = merge_child_tracks(tracks, frame_diag=frame_diag)
        info["raw_track_count"] = raw_track_count
        info["person_cluster_count"] = len(tracks)
        info["track_merge_events"] = merge_events
        moments = score_windows(
            video_path=video_path,
            tracks=tracks,
            info=info,
            output_dir=output_dir,
            top_n=args.top_n,
            make_clips=args.make_clips,
            debug_candidates=args.debug_candidates,
        )
        all_moments.extend(moments)
        all_results.append(
            {
                "video": str(video_path),
                "info": info,
                "tracks": track_summary(tracks),
                "moments": moments,
            }
        )

    summary = {
        "input": str(args.input),
        "output": str(output_dir),
        "model": args.model,
        "windows_json": str(args.windows_json) if args.windows_json else None,
        "development_dimensions": DEVELOPMENT_DIMENSIONS,
        "results": all_results,
        "limitations": [
            "匿名轨迹不等同于儿童真实身份。",
            "发展维度为启发式弱标签，必须人工复核。",
            "当前仅分析视觉信号，音频保留在输出短视频中但未做语义识别。",
        ],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_csv(all_moments, output_dir / "moments.csv")
    print(f"done: {output_dir / 'summary.json'}")
    print(f"moments: {len(all_moments)}")


if __name__ == "__main__":
    main()

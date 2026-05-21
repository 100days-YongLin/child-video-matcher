from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np
from ultralytics import YOLO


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
    appearance: list[float]


@dataclass
class Track:
    track_id: int
    detections: list[Detection] = field(default_factory=list)

    def add(self, det: Detection) -> None:
        self.detections.append(det)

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


def cut_clip(video_path: Path, start: float, end: float, output_path: Path) -> bool:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    duration = max(0.1, end - start)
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
        "-c",
        "copy",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0 and output_path.exists()


def detect_tracks(
    video_path: Path,
    model: YOLO,
    sample_fps: float,
    conf: float,
    imgsz: int,
    max_seconds: float | None,
    max_height_ratio: float,
    max_area_ratio: float,
) -> tuple[dict[int, Track], dict[str, Any]]:
    info = video_info(video_path)
    fps = info["fps"] or 25.0
    frame_step = max(1, int(round(fps / sample_fps)))
    max_frame = info["frames"]
    if max_seconds:
        max_frame = min(max_frame, int(max_seconds * fps))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    tracks: dict[int, Track] = {}
    frame_index = 0
    processed = 0
    while frame_index < max_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok:
            break
        t = frame_index / fps
        results = model.track(
            frame,
            persist=True,
            classes=[0],
            conf=conf,
            imgsz=imgsz,
            tracker="bytetrack.yaml",
            verbose=False,
        )
        result = results[0]
        if result.boxes is not None and result.boxes.id is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            ids = result.boxes.id.cpu().numpy().astype(int)
            confs = result.boxes.conf.cpu().numpy()
            height, width = frame.shape[:2]
            frame_area = float(width * height)
            for bbox_arr, track_id, det_conf in zip(boxes, ids, confs):
                bbox = tuple(float(v) for v in bbox_arr)
                x1, y1, x2, y2 = bbox
                height_ratio = max(0.0, (y2 - y1) / float(height))
                area_ratio = max(0.0, (x2 - x1) * (y2 - y1) / frame_area)
                if (
                    area_ratio < 0.001
                    or area_ratio > max_area_ratio
                    or height_ratio > max_height_ratio
                ):
                    continue
                det = Detection(
                    t=t,
                    frame_index=frame_index,
                    bbox=bbox,
                    conf=float(det_conf),
                    center=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                    area_ratio=float(area_ratio),
                    sharpness=crop_sharpness(frame, bbox),
                    appearance=crop_appearance(frame, bbox),
                )
                tracks.setdefault(track_id, Track(track_id)).add(det)
        processed += 1
        frame_index += frame_step
    cap.release()

    info["sample_fps"] = sample_fps
    info["processed_frames"] = processed
    info["child_filter"] = {
        "max_height_ratio": max_height_ratio,
        "max_area_ratio": max_area_ratio,
    }
    return tracks, info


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
) -> list[dict[str, Any]]:
    width, height = info["width"], info["height"]
    frame_diag = math.hypot(width, height) or 1.0
    duration = info["duration_sec"]
    moments: list[dict[str, Any]] = []
    window = 12.0
    step = 4.0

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
            coverage = len(dets) / max(1.0, (end - start) * info["sample_fps"])
            motion = track.movement_px(start, end)
            motion_norm = min(1.0, motion / (frame_diag * 0.65))
            clarity = min(1.0, float(np.mean([d.sharpness for d in dets])) / 280.0)
            confidence = float(np.mean([d.conf for d in dets]))
            nearby = nearby_count(track_id, dets, tracks, start, end, frame_diag)
            interaction_norm = min(1.0, nearby / max(1, len(dets)))
            stability = min(1.0, coverage)
            score = (
                0.35 * motion_norm
                + 0.25 * interaction_norm
                + 0.20 * clarity
                + 0.15 * confidence
                + 0.05 * stability
            )
            if score < 0.22:
                start += step
                continue
            primary, secondary, description = dimension_for_window(
                motion_norm, interaction_norm, stability
            )
            mid_det = dets[len(dets) // 2]
            safe_name = f"{video_path.stem}_track{track_id}_{int(start*1000):08d}"
            thumbnail_path = output_dir / "thumbnails" / f"{safe_name}.jpg"
            clip_path = output_dir / "clips" / f"{safe_name}.mp4"
            moments.append(
                {
                    "video": str(video_path),
                    "track_id": int(track_id),
                    "anonymous_child_id": f"{video_path.stem}#T{int(track_id)}",
                    "start_sec": round(start, 3),
                    "end_sec": round(end, 3),
                    "duration_sec": round(end - start, 3),
                    "score": round(float(score), 4),
                    "primary_dimension": primary,
                    "primary_dimension_name": DEVELOPMENT_DIMENSIONS[primary],
                    "secondary_dimensions": secondary,
                    "description": description,
                    "quality": {
                        "motion_norm": round(float(motion_norm), 4),
                        "interaction_norm": round(float(interaction_norm), 4),
                        "clarity": round(float(clarity), 4),
                        "confidence": round(float(confidence), 4),
                        "coverage": round(float(coverage), 4),
                    },
                    "thumbnail": str(thumbnail_path),
                    "clip": str(clip_path) if make_clips else "",
                    "_mid_time": float(mid_det.t),
                    "_mid_bbox": [float(v) for v in mid_det.bbox],
                    "review_required": True,
                    "notes": "弱标签候选结果；真实发展标签需结合原声与老师人工复核。",
                }
            )
            start += step

    selected: list[dict[str, Any]] = []
    for moment in sorted(moments, key=lambda x: x["score"], reverse=True):
        overlap = False
        for chosen in selected:
            if moment["video"] != chosen["video"]:
                continue
            if moment["track_id"] != chosen["track_id"]:
                continue
            latest_start = max(moment["start_sec"], chosen["start_sec"])
            earliest_end = min(moment["end_sec"], chosen["end_sec"])
            if latest_start < earliest_end:
                overlap = True
                break
        if not overlap:
            selected.append(moment)
        if len(selected) >= top_n:
            break

    for moment in selected:
        frame = extract_frame(video_path, float(moment["_mid_time"]))
        thumbnail_path = Path(moment["thumbnail"])
        if frame is not None:
            draw_thumbnail(
                frame,
                tuple(moment["_mid_bbox"]),
                f"track {moment['track_id']} {moment['primary_dimension_name']}",
                thumbnail_path,
            )
        if make_clips and moment["clip"]:
            clip_path = Path(moment["clip"])
            clip_created = cut_clip(
                video_path,
                max(0.0, float(moment["start_sec"])),
                float(moment["end_sec"]),
                clip_path,
            )
            if not clip_created:
                moment["clip"] = ""
        moment.pop("_mid_time", None)
        moment.pop("_mid_bbox", None)
    return selected


def track_summary(tracks: dict[int, Track]) -> list[dict[str, Any]]:
    rows = []
    for track_id, track in sorted(tracks.items()):
        if not track.detections:
            continue
        rows.append(
            {
                "track_id": int(track_id),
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
        "track_id",
        "start_sec",
        "end_sec",
        "duration_sec",
        "score",
        "primary_dimension",
        "primary_dimension_name",
        "secondary_dimensions",
        "description",
        "thumbnail",
        "clip",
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
    parser.add_argument("--top-n", default=5, type=int, help="Moments per video.")
    parser.add_argument(
        "--max-height-ratio",
        default=0.42,
        type=float,
        help="Filter likely adults as primary subjects by bbox/frame height.",
    )
    parser.add_argument(
        "--max-area-ratio",
        default=0.055,
        type=float,
        help="Filter likely adults/near-camera subjects by bbox/frame area.",
    )
    parser.add_argument("--limit-videos", default=None, type=int, help="Limit number of videos.")
    parser.add_argument("--max-seconds", default=None, type=float, help="Debug limit per video.")
    parser.add_argument("--make-clips", action="store_true", help="Cut original-audio clips.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    videos = find_videos(args.input)
    if args.limit_videos:
        videos = videos[: args.limit_videos]
    if not videos:
        raise SystemExit(f"No videos found in {args.input}")

    model = YOLO(args.model)
    all_results: list[dict[str, Any]] = []
    all_moments: list[dict[str, Any]] = []
    for index, video_path in enumerate(videos, start=1):
        print(f"[{index}/{len(videos)}] analyzing {video_path}")
        tracks, info = detect_tracks(
            video_path=video_path,
            model=model,
            sample_fps=args.sample_fps,
            conf=args.conf,
            imgsz=args.imgsz,
            max_seconds=args.max_seconds,
            max_height_ratio=args.max_height_ratio,
            max_area_ratio=args.max_area_ratio,
        )
        moments = score_windows(
            video_path=video_path,
            tracks=tracks,
            info=info,
            output_dir=output_dir,
            top_n=args.top_n,
            make_clips=args.make_clips,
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

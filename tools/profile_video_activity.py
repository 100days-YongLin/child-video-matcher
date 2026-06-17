from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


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


def ffprobe_keyframe_times(video_path: Path) -> list[float]:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return []
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-skip_frame",
        "nokey",
        "-select_streams",
        "v:0",
        "-show_entries",
        "frame=best_effort_timestamp_time",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        return []
    times: list[float] = []
    for line in result.stdout.splitlines():
        value = line.strip().split(",", maxsplit=1)[0]
        if not value or value == "N/A":
            continue
        try:
            times.append(float(value))
        except ValueError:
            continue
    if times:
        first_time = times[0]
        times = [max(0.0, t - first_time) for t in times]
    return times


def scaled_dimensions(width: int, height: int, scale_width: int) -> tuple[int, int]:
    if width <= 0 or height <= 0:
        raise ValueError("Invalid video dimensions")
    out_width = min(scale_width, width)
    out_height = max(2, int(round(height * (out_width / width))))
    if out_height % 2:
        out_height += 1
    return out_width, out_height


def iter_keyframes(
    video_path: Path,
    info: dict[str, Any],
    scale_width: int,
) -> Iterator[np.ndarray]:
    out_width, out_height = scaled_dimensions(int(info["width"]), int(info["height"]), scale_width)
    frame_size = out_width * out_height * 3
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-skip_frame",
        "nokey",
        "-i",
        str(video_path),
        "-vf",
        f"scale={out_width}:{out_height}",
        "-pix_fmt",
        "bgr24",
        "-vsync",
        "0",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    proc: subprocess.Popen[bytes] | None = None
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdout is not None
        while True:
            raw = proc.stdout.read(frame_size)
            if len(raw) != frame_size:
                break
            yield np.frombuffer(raw, dtype=np.uint8).reshape((out_height, out_width, 3)).copy()
        proc.stdout.close()
        proc.wait(timeout=10)
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()


def merge_windows(windows: list[tuple[float, float]], merge_gap: float) -> list[tuple[float, float]]:
    if not windows:
        return []
    merged: list[tuple[float, float]] = []
    cur_start, cur_end = sorted(windows)[0]
    for start, end in sorted(windows)[1:]:
        if start <= cur_end + merge_gap:
            cur_end = max(cur_end, end)
        else:
            merged.append((cur_start, cur_end))
            cur_start, cur_end = start, end
    merged.append((cur_start, cur_end))
    return merged


def profile_video(
    video_path: Path,
    output_dir: Path,
    scale_width: int,
    motion_threshold: float,
    changed_ratio_threshold: float,
    buffer_before: float,
    buffer_after: float,
    merge_gap: float,
    thumbnails_per_video: int,
    use_ffprobe: bool,
    estimated_keyframe_step: float,
) -> dict[str, Any]:
    info = video_info(video_path)
    key_times = ffprobe_keyframe_times(video_path) if use_ffprobe else []
    duration = float(info["duration_sec"] or 0.0)
    prev_gray: np.ndarray | None = None
    active_samples: list[dict[str, float]] = []
    metrics: list[dict[str, float]] = []
    thumbs_dir = output_dir / "thumbnails" / video_path.stem
    thumbs_written = 0

    frames: list[tuple[int, np.ndarray]] = list(enumerate(iter_keyframes(video_path, info, scale_width)))
    estimated_step = duration / max(1, len(frames) - 1) if duration and len(frames) > 1 else estimated_keyframe_step
    for index, frame in frames:
        if index < len(key_times):
            t = key_times[index]
        elif key_times:
            step = key_times[-1] / max(1, len(key_times) - 1)
            t = key_times[-1] + step * (index - len(key_times) + 1)
        else:
            t = index * estimated_step
        if duration and t > duration:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        motion = 0.0
        changed_ratio = 0.0
        if prev_gray is not None:
            diff = cv2.absdiff(gray, prev_gray)
            motion = float(np.mean(diff))
            changed_ratio = float(np.mean(diff > 20))
        prev_gray = gray

        active = motion >= motion_threshold or changed_ratio >= changed_ratio_threshold
        metrics.append(
            {
                "time_sec": t,
                "brightness": brightness,
                "motion": motion,
                "changed_ratio": changed_ratio,
                "active": 1.0 if active else 0.0,
            }
        )
        if active:
            active_samples.append(metrics[-1])
            if thumbs_written < thumbnails_per_video:
                thumbs_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(thumbs_dir / f"{int(t):08d}.jpg"), frame)
                thumbs_written += 1

    raw_windows = []
    for sample in active_samples:
        start = max(0.0, sample["time_sec"] - buffer_before)
        end = sample["time_sec"] + buffer_after
        if duration:
            if start >= duration:
                continue
            end = min(duration, end)
        if end > start:
            raw_windows.append((start, end))
    windows = merge_windows(raw_windows, merge_gap=merge_gap)
    active_sec = sum(end - start for start, end in windows)
    avg_motion = float(np.mean([m["motion"] for m in metrics])) if metrics else 0.0
    max_motion = float(np.max([m["motion"] for m in metrics])) if metrics else 0.0

    return {
        "video": str(video_path),
        "video_name": video_path.name,
        "duration_sec": round(duration, 3),
        "keyframes": len(metrics),
        "active_keyframes": len(active_samples),
        "active_sec": round(active_sec, 3),
        "active_ratio": round(active_sec / duration, 4) if duration else 0.0,
        "avg_motion": round(avg_motion, 4),
        "max_motion": round(max_motion, 4),
        "windows": [
            {
                "start": round(start, 3),
                "end": round(end, 3),
                "duration_sec": round(end - start, 3),
            }
            for start, end in windows
        ],
    }


def write_summary_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    fields = [
        "video_name",
        "duration_sec",
        "keyframes",
        "active_keyframes",
        "active_sec",
        "active_ratio",
        "avg_motion",
        "max_motion",
        "windows_count",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "video_name": row["video_name"],
                    "duration_sec": row["duration_sec"],
                    "keyframes": row["keyframes"],
                    "active_keyframes": row["active_keyframes"],
                    "active_sec": row["active_sec"],
                    "active_ratio": row["active_ratio"],
                    "avg_motion": row["avg_motion"],
                    "max_motion": row["max_motion"],
                    "windows_count": len(row["windows"]),
                }
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build active windows from keyframe-only motion profiling.")
    parser.add_argument("--input", required=True, type=Path, help="Video file or folder.")
    parser.add_argument("--output", required=True, type=Path, help="Output folder.")
    parser.add_argument("--scale-width", default=320, type=int, help="Scaled keyframe width.")
    parser.add_argument("--motion-threshold", default=3.0, type=float, help="Mean gray-diff threshold.")
    parser.add_argument(
        "--changed-ratio-threshold",
        default=0.01,
        type=float,
        help="Ratio of pixels whose gray diff is greater than 20.",
    )
    parser.add_argument("--buffer-before", default=20.0, type=float, help="Seconds to keep before active keyframes.")
    parser.add_argument("--buffer-after", default=30.0, type=float, help="Seconds to keep after active keyframes.")
    parser.add_argument("--merge-gap", default=60.0, type=float, help="Merge windows separated by this gap.")
    parser.add_argument("--limit-videos", default=None, type=int, help="Debug limit.")
    parser.add_argument("--thumbnails-per-video", default=8, type=int, help="Write sample active thumbnails per video.")
    parser.add_argument(
        "--no-ffprobe",
        action="store_true",
        help="Skip keyframe timestamp probing and estimate timestamps evenly. Faster but less precise.",
    )
    parser.add_argument(
        "--estimated-keyframe-step",
        default=4.0,
        type=float,
        help="Seconds per keyframe when --no-ffprobe is used.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    videos = find_videos(args.input)
    if args.limit_videos:
        videos = videos[: args.limit_videos]
    if not videos:
        raise SystemExit(f"No videos found in {args.input}")

    rows: list[dict[str, Any]] = []
    for index, video in enumerate(videos, start=1):
        print(f"[{index}/{len(videos)}] profiling {video}", flush=True)
        rows.append(
            profile_video(
                video_path=video,
                output_dir=args.output,
                scale_width=args.scale_width,
                motion_threshold=args.motion_threshold,
                changed_ratio_threshold=args.changed_ratio_threshold,
                buffer_before=args.buffer_before,
                buffer_after=args.buffer_after,
                merge_gap=args.merge_gap,
                thumbnails_per_video=args.thumbnails_per_video,
                use_ffprobe=not args.no_ffprobe,
                estimated_keyframe_step=args.estimated_keyframe_step,
            )
        )

    result = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "method": "ffmpeg -skip_frame nokey keyframe motion profile",
        "parameters": {
            "scale_width": args.scale_width,
            "motion_threshold": args.motion_threshold,
            "changed_ratio_threshold": args.changed_ratio_threshold,
            "buffer_before": args.buffer_before,
            "buffer_after": args.buffer_after,
            "merge_gap": args.merge_gap,
            "use_ffprobe": not args.no_ffprobe,
            "estimated_keyframe_step": args.estimated_keyframe_step,
        },
        "videos": rows,
    }
    (args.output / "active_windows.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_summary_csv(rows, args.output / "video_activity_summary.csv")
    print(f"done: {args.output / 'active_windows.json'}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import time
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np

from identity_features import find_images, imread_unicode, imwrite_unicode
from video_quality import SafeVideoPath, cut_accurate_clip, frame_quality


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def find_videos(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in VIDEO_EXTENSIONS else []
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)


def video_info(video_path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return {"fps": float(fps), "width": width, "height": height}


def iter_ffmpeg_frames(video_path: Path, sample_fps: float) -> Iterator[tuple[float, np.ndarray]]:
    info = video_info(video_path)
    width, height = int(info["width"]), int(info["height"])
    frame_size = width * height * 3
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with SafeVideoPath(video_path) as safe_path:
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(safe_path),
            "-vf",
            f"fps={sample_fps}",
            "-pix_fmt",
            "bgr24",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdout is not None
        index = 0
        while True:
            raw = proc.stdout.read(frame_size)
            if len(raw) != frame_size:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
            yield index / sample_fps, frame
            index += 1
        proc.stdout.close()
        proc.wait(timeout=30)


def parse_child_name(path: Path) -> str:
    parts = path.stem.split("-")
    if len(parts) >= 4:
        return parts[-2]
    if len(parts) >= 2:
        return parts[0]
    return path.stem


def normalize(vector: np.ndarray) -> np.ndarray:
    return vector.astype(np.float32) / max(float(np.linalg.norm(vector)), 1e-6)


def make_face_app(device: str, det_size: int) -> Any:
    import insightface

    providers = ["CPUExecutionProvider"] if device == "cpu" else ["CUDAExecutionProvider", "CPUExecutionProvider"]
    app = insightface.app.FaceAnalysis(providers=providers)
    app.prepare(ctx_id=0 if device != "cpu" else -1, det_size=(det_size, det_size))
    return app


def largest_face(faces: list[Any]) -> Any | None:
    if not faces:
        return None
    return max(faces, key=lambda face: float((face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])))


def build_face_gallery(face_dir: Path, app: Any) -> dict[str, Any]:
    by_child: dict[str, list[np.ndarray]] = defaultdict(list)
    for image_path in find_images(face_dir):
        image = imread_unicode(image_path)
        if image is None:
            continue
        face = largest_face(app.get(image))
        if face is not None:
            by_child[parse_child_name(image_path)].append(normalize(face.embedding))
    children = sorted(by_child)
    embeddings = np.stack([normalize(np.mean(by_child[child], axis=0)) for child in children], axis=0)
    return {"children": children, "embeddings": embeddings}


def confidence_for(score: float, margin: float) -> str:
    if score >= 0.26 and margin >= 0.040:
        return "high"
    if score >= 0.18 and margin >= 0.020:
        return "medium"
    return "low"


def draw_thumb(frame: np.ndarray, bbox: list[float], label: str, path: Path) -> None:
    image = frame.copy()
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    cv2.rectangle(image, (x1, y1), (x2, y2), (30, 220, 80), 3)
    cv2.putText(image, label, (max(0, x1), max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 220, 80), 2)
    imwrite_unicode(path, image)


def scan_videos(args: argparse.Namespace, gallery: dict[str, Any], app: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    children = gallery["children"]
    gallery_embeddings = gallery["embeddings"]
    videos = [video for video in find_videos(args.input) if args.date_token in video.name or args.date_token in str(video.parent)]
    for video_index, video in enumerate(videos, start=1):
        print(f"[{video_index}/{len(videos)}] scanning {video}")
        for t, frame in iter_ffmpeg_frames(video, args.sample_fps):
            if not frame_quality(frame).decode_valid:
                continue
            faces = app.get(frame)
            for face_index, face in enumerate(faces):
                x1, y1, x2, y2 = [float(v) for v in face.bbox.tolist()]
                width, height = max(0.0, x2 - x1), max(0.0, y2 - y1)
                if width < args.min_face_size or height < args.min_face_size:
                    continue
                embedding = normalize(face.embedding)
                similarities = gallery_embeddings @ embedding
                order = np.argsort(similarities)[::-1]
                top_idx = int(order[0])
                second = float(similarities[int(order[1])]) if len(order) > 1 else 0.0
                score = float(similarities[top_idx])
                margin = score - second
                confidence = confidence_for(score, margin)
                if confidence == "low" and score < args.keep_low_above:
                    continue
                child = children[top_idx]
                thumb = args.output / "thumbnails" / f"{video.stem}_{int(t*1000):08d}_{face_index}_{child}.jpg"
                draw_thumb(frame, [x1, y1, x2, y2], f"{child} {score:.2f}", thumb)
                rows.append(
                    {
                        "child_name": child,
                        "confidence": confidence,
                        "face_similarity": round(score, 4),
                        "face_margin": round(margin, 4),
                        "face_det_score": round(float(face.det_score), 4),
                        "video": str(video),
                        "video_name": video.name,
                        "start_sec": round(max(0.0, t - args.clip_radius_sec), 3),
                        "end_sec": round(t + args.clip_radius_sec, 3),
                        "target_time_sec": round(t, 3),
                        "face_bbox": [round(v, 2) for v in [x1, y1, x2, y2]],
                        "thumbnail": str(thumb),
                        "evidence": f"full-video face scan; face_similarity={score:.3f}; margin={margin:.3f}",
                    }
                )
    return rows


def select_per_child(rows: list[dict[str, Any]], children: list[str], per_child: int, min_gap_sec: float) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    by_child: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_child[str(row["child_name"])].append(row)
    for child in children:
        used: list[tuple[str, float]] = []
        for row in sorted(by_child.get(child, []), key=lambda item: (float(item["face_similarity"]), float(item["face_margin"])), reverse=True):
            start = float(row["start_sec"])
            video = str(row["video_name"])
            if any(video == used_video and math.fabs(start - used_start) < min_gap_sec for used_video, used_start in used):
                continue
            selected.append(row)
            used.append((video, start))
            if len(used) >= per_child:
                break
    return selected


def make_selected_clips(rows: list[dict[str, Any]], output_dir: Path) -> None:
    clip_dir = output_dir / "clips"
    for index, row in enumerate(rows, start=1):
        video = Path(str(row["video"]))
        child = str(row["child_name"])
        start = float(row["start_sec"])
        end = float(row["end_sec"])
        clip_path = clip_dir / f"{child}_{Path(video).stem}_{int(float(row['target_time_sec'])*1000):08d}.mp4"
        ok, error = cut_accurate_clip(video, start, end, clip_path)
        row["clip"] = str(clip_path) if ok else ""
        row["clip_error"] = error[:160] if not ok else ""
        if index % 10 == 0:
            print(f"cut clips {index}/{len(rows)}")


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan 5/19 videos and retrieve child face matches.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--face-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--date-token", default="20260519")
    parser.add_argument("--sample-fps", default=1.0, type=float)
    parser.add_argument("--det-size", default=640, type=int)
    parser.add_argument("--min-face-size", default=24.0, type=float)
    parser.add_argument("--keep-low-above", default=0.13, type=float)
    parser.add_argument("--per-child", default=3, type=int)
    parser.add_argument("--min-gap-sec", default=25.0, type=float)
    parser.add_argument("--clip-radius-sec", default=6.0, type=float)
    parser.add_argument("--make-clips", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    app = make_face_app(args.device, args.det_size)
    gallery = build_face_gallery(args.face_dir, app)
    all_rows = scan_videos(args, gallery, app)
    selected = select_per_child(all_rows, gallery["children"], args.per_child, args.min_gap_sec)
    if args.make_clips:
        make_selected_clips(selected, args.output)
    fields = [
        "child_name",
        "confidence",
        "face_similarity",
        "face_margin",
        "face_det_score",
        "video_name",
        "video",
        "start_sec",
        "end_sec",
        "target_time_sec",
        "face_bbox",
        "thumbnail",
        "clip",
        "clip_error",
        "evidence",
    ]
    write_csv(args.output / "all_face_matches.csv", all_rows, fields)
    write_csv(args.output / "child_video_matches.csv", selected, fields)
    summary = {
        "children": len(gallery["children"]),
        "all_matches": len(all_rows),
        "selected_matches": len(selected),
        "per_child": args.per_child,
        "confidence_counts": {level: sum(1 for row in selected if row["confidence"] == level) for level in ["high", "medium", "low"]},
        "children_without_high_or_medium": [
            child
            for child in gallery["children"]
            if not any(row["child_name"] == child and row["confidence"] in {"high", "medium"} for row in selected)
        ],
        "elapsed_sec": round(time.perf_counter() - started, 3),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

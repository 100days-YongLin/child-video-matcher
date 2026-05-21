from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from insightface.app import FaceAnalysis


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class GalleryFace:
    child_id: str
    class_name: str
    image_path: str
    embedding: np.ndarray
    det_score: float
    bbox: list[float]


def imread_unicode(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path: Path, image: np.ndarray) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".jpg"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        return False
    encoded.tofile(str(path))
    return True


def parse_child_name(path: Path) -> tuple[str, str]:
    stem = path.stem
    parts = stem.split("-")
    if len(parts) >= 3:
        return "-".join(parts[:2]), parts[-1]
    return "", stem


def find_files(root: Path, extensions: set[str]) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in extensions else []
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in extensions)


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm <= 1e-9:
        return vec
    return vec / norm


def build_app(det_size: int, gpu_id: int, det_thresh: float) -> FaceAnalysis:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    app = FaceAnalysis(name="buffalo_l", providers=providers)
    app.prepare(ctx_id=gpu_id, det_size=(det_size, det_size), det_thresh=det_thresh)
    return app


def largest_face(faces: list[Any]) -> Any | None:
    if not faces:
        return None
    return max(faces, key=lambda f: max(0.0, (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])))


def padded_variants(image: np.ndarray) -> list[np.ndarray]:
    variants = [image]
    h, w = image.shape[:2]
    for ratio in (0.18, 0.35, 0.55):
        pad_x = int(w * ratio)
        pad_y = int(h * ratio)
        variants.append(
            cv2.copyMakeBorder(
                image,
                pad_y,
                pad_y,
                pad_x,
                pad_x,
                cv2.BORDER_CONSTANT,
                value=(128, 128, 128),
            )
        )
    return variants


def best_face_with_padding(app: FaceAnalysis, image: np.ndarray) -> Any | None:
    best = None
    best_area = -1.0
    for variant in padded_variants(image):
        face = largest_face(app.get(variant))
        if face is None:
            continue
        area = max(0.0, (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]))
        if area > best_area:
            best = face
            best_area = area
    return best


def build_gallery(app: FaceAnalysis, face_dir: Path, output_dir: Path) -> list[GalleryFace]:
    rows: list[GalleryFace] = []
    bad_rows: list[dict[str, Any]] = []
    for image_path in find_files(face_dir, IMAGE_EXTENSIONS):
        image = imread_unicode(image_path)
        if image is None:
            bad_rows.append({"image": str(image_path), "reason": "read_failed"})
            continue
        face = best_face_with_padding(app, image)
        if face is None:
            bad_rows.append({"image": str(image_path), "reason": "no_face"})
            continue
        class_name, child_id = parse_child_name(image_path)
        rows.append(
            GalleryFace(
                child_id=child_id,
                class_name=class_name,
                image_path=str(image_path),
                embedding=l2_normalize(face.embedding.astype(np.float32)),
                det_score=float(face.det_score),
                bbox=[float(v) for v in face.bbox],
            )
        )
    (output_dir / "gallery_errors.json").write_text(
        json.dumps(bad_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return rows


def gallery_report(gallery: list[GalleryFace], output_dir: Path) -> dict[str, Any]:
    sims: list[dict[str, Any]] = []
    max_impostor = -1.0
    for i, left in enumerate(gallery):
        for j in range(i + 1, len(gallery)):
            right = gallery[j]
            sim = float(np.dot(left.embedding, right.embedding))
            max_impostor = max(max_impostor, sim)
            sims.append(
                {
                    "left": left.child_id,
                    "right": right.child_id,
                    "similarity": round(sim, 4),
                }
            )
    sims.sort(key=lambda x: x["similarity"], reverse=True)
    report = {
        "gallery_count": len(gallery),
        "max_impostor_similarity": round(max_impostor, 4) if sims else None,
        "top_impostor_pairs": sims[:20],
    }
    (output_dir / "gallery_similarity.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def match_face(embedding: np.ndarray, gallery: list[GalleryFace]) -> tuple[GalleryFace, float, float]:
    scores = [(g, float(np.dot(embedding, g.embedding))) for g in gallery]
    scores.sort(key=lambda x: x[1], reverse=True)
    best = scores[0]
    second = scores[1][1] if len(scores) > 1 else -1.0
    return best[0], best[1], best[1] - second


def draw_match(
    frame: np.ndarray,
    bbox: list[float],
    label: str,
) -> np.ndarray:
    image = frame.copy()
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 80), 3)
    cv2.putText(
        image,
        label,
        (max(0, x1), max(24, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 80),
        2,
        cv2.LINE_AA,
    )
    return image


def scan_video(
    app: FaceAnalysis,
    video_path: Path,
    gallery: list[GalleryFace],
    output_dir: Path,
    sample_fps: float,
    threshold: float,
    min_margin: float,
    max_seconds: float | None,
) -> list[dict[str, Any]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [{"video": str(video_path), "error": "open_failed"}]
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    max_frame = frame_count
    if max_seconds:
        max_frame = min(max_frame, int(max_seconds * fps))
    step = max(1, int(round(fps / sample_fps)))
    rows: list[dict[str, Any]] = []
    frame_index = 0
    while frame_index < max_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok:
            break
        t = frame_index / fps
        faces = app.get(frame)
        for face_index, face in enumerate(faces):
            if face.det_score < 0.45:
                continue
            emb = l2_normalize(face.embedding.astype(np.float32))
            best, score, margin = match_face(emb, gallery)
            accepted = score >= threshold and margin >= min_margin
            row = {
                "video": str(video_path),
                "time_sec": round(float(t), 3),
                "frame_index": int(frame_index),
                "face_index": int(face_index),
                "matched_child": best.child_id,
                "matched_class": best.class_name,
                "similarity": round(float(score), 4),
                "margin": round(float(margin), 4),
                "face_det_score": round(float(face.det_score), 4),
                "accepted": accepted,
                "bbox": [round(float(v), 2) for v in face.bbox],
            }
            if accepted:
                safe_name = f"{video_path.stem}_{int(t*1000):08d}_{best.child_id}_{score:.3f}.jpg"
                out_path = output_dir / "matches" / safe_name
                label = f"{best.child_id} {score:.2f}"
                imwrite_unicode(out_path, draw_match(frame, row["bbox"], label))
                row["snapshot"] = str(out_path)
            else:
                row["snapshot"] = ""
            rows.append(row)
        frame_index += step
    cap.release()
    return rows


def write_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "video",
        "time_sec",
        "frame_index",
        "face_index",
        "matched_child",
        "matched_class",
        "similarity",
        "margin",
        "face_det_score",
        "accepted",
        "bbox",
        "snapshot",
        "error",
    ]
    with output_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe child face matching from roster photos.")
    parser.add_argument("--face-dir", required=True, type=Path)
    parser.add_argument("--video-dir", required=True, type=Path)
    parser.add_argument("--output", default=Path("outputs/face_probe"), type=Path)
    parser.add_argument("--sample-fps", default=0.5, type=float)
    parser.add_argument("--threshold", default=0.34, type=float)
    parser.add_argument("--min-margin", default=0.03, type=float)
    parser.add_argument("--det-size", default=1280, type=int)
    parser.add_argument("--det-thresh", default=0.35, type=float)
    parser.add_argument("--gpu-id", default=0, type=int)
    parser.add_argument("--limit-videos", default=None, type=int)
    parser.add_argument("--max-seconds", default=None, type=float)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    app = build_app(det_size=args.det_size, gpu_id=args.gpu_id, det_thresh=args.det_thresh)
    gallery = build_gallery(app, args.face_dir, args.output)
    if not gallery:
        raise SystemExit("No gallery faces were detected.")
    gallery_rows = [
        {
            "child_id": g.child_id,
            "class_name": g.class_name,
            "image_path": g.image_path,
            "det_score": round(g.det_score, 4),
            "bbox": g.bbox,
        }
        for g in gallery
    ]
    (args.output / "gallery.json").write_text(
        json.dumps(gallery_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = gallery_report(gallery, args.output)

    videos = find_files(args.video_dir, VIDEO_EXTENSIONS)
    if args.limit_videos:
        videos = videos[: args.limit_videos]
    all_rows: list[dict[str, Any]] = []
    for index, video_path in enumerate(videos, start=1):
        print(f"[{index}/{len(videos)}] face scan {video_path}")
        all_rows.extend(
            scan_video(
                app=app,
                video_path=video_path,
                gallery=gallery,
                output_dir=args.output,
                sample_fps=args.sample_fps,
                threshold=args.threshold,
                min_margin=args.min_margin,
                max_seconds=args.max_seconds,
            )
        )
    accepted = [r for r in all_rows if r.get("accepted")]
    summary = {
        "gallery_count": len(gallery),
        "videos_scanned": len(videos),
        "face_observations": len([r for r in all_rows if not r.get("error")]),
        "accepted_matches": len(accepted),
        "unique_matched_children": sorted({r["matched_child"] for r in accepted}),
        "gallery_similarity": report,
        "settings": {
            "sample_fps": args.sample_fps,
            "threshold": args.threshold,
            "min_margin": args.min_margin,
            "det_size": args.det_size,
            "det_thresh": args.det_thresh,
            "gpu_id": args.gpu_id,
        },
    }
    write_csv(all_rows, args.output / "face_matches.csv")
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Iterator
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from ultralytics import YOLO


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class GalleryItem:
    child_id: str
    class_name: str
    image_path: str
    variant_index: int
    embedding: torch.Tensor


def find_files(root: Path, extensions: set[str]) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in extensions else []
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in extensions)


def imread_unicode(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path: Path, image: np.ndarray) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        return False
    encoded.tofile(str(path))
    return True


def parse_child_name(path: Path) -> tuple[str, str]:
    parts = path.stem.split("-")
    if len(parts) >= 3:
        return "-".join(parts[:2]), parts[-1]
    return "", path.stem


def crop_bbox(frame: np.ndarray, bbox: list[float], pad_ratio: float = 0.08) -> np.ndarray | None:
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


def gallery_variants(image: np.ndarray) -> list[np.ndarray]:
    h, w = image.shape[:2]
    variants = [image]
    variants.append(image[int(h * 0.25) :, :])
    variants.append(image[int(h * 0.38) :, :])
    x1 = int(w * 0.12)
    x2 = int(w * 0.88)
    variants.append(image[int(h * 0.20) :, x1:x2])
    return [v for v in variants if v.size > 0]


def load_clip(device: str):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-32",
        pretrained="laion2b_s34b_b79k",
        device=device,
    )
    model.eval()
    mean = torch.tensor((0.48145466, 0.4578275, 0.40821073), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.26862954, 0.26130258, 0.27577711), device=device).view(1, 3, 1, 1)
    return model, (mean, std)


def preprocess_clip_batch(images: list[np.ndarray], device: str, norm_params: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    resized = []
    for image in images:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        resized.append(rgb)
    arr = np.stack(resized, axis=0)
    tensor = torch.from_numpy(arr).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2).div_(255.0)
    mean, std = norm_params
    return (tensor - mean) / std


@torch.inference_mode()
def embed_images(model, preprocess, images: list[np.ndarray], device: str, batch_size: int) -> torch.Tensor:
    feats: list[torch.Tensor] = []
    for i in range(0, len(images), batch_size):
        batch = images[i : i + batch_size]
        tensor = preprocess_clip_batch(batch, device, preprocess)
        emb = model.encode_image(tensor)
        emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        feats.append(emb.detach().cpu())
    return torch.cat(feats, dim=0)


def build_gallery(face_dir: Path, model, preprocess, device: str, batch_size: int) -> list[GalleryItem]:
    items: list[GalleryItem] = []
    for path in find_files(face_dir, IMAGE_EXTENSIONS):
        image = imread_unicode(path)
        if image is None:
            continue
        variants = gallery_variants(image)
        embeddings = embed_images(model, preprocess, variants, device, batch_size)
        class_name, child_id = parse_child_name(path)
        for variant_index, embedding in enumerate(embeddings):
            embedding = embedding / embedding.norm().clamp_min(1e-6)
            items.append(GalleryItem(child_id, class_name, str(path), variant_index, embedding))
    return items


def draw_detection(frame: np.ndarray, bbox: list[float], label: str) -> np.ndarray:
    image = frame.copy()
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 80), 3)
    cv2.putText(image, label, (max(0, x1), max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 80), 2)
    return image


def match_embedding(embedding: torch.Tensor, gallery: list[GalleryItem], top_k: int) -> list[dict[str, Any]]:
    matrix = torch.stack([g.embedding for g in gallery])
    scores = matrix @ embedding
    values, indices = torch.topk(scores, k=min(top_k, len(gallery)))
    rows = []
    for value, index in zip(values.tolist(), indices.tolist()):
        item = gallery[index]
        rows.append(
            {
                "child_id": item.child_id,
                "class_name": item.class_name,
                "similarity": round(float(value), 4),
                "image_path": item.image_path,
            }
        )
    return rows


def gallery_matrix(gallery: list[GalleryItem], device: str) -> torch.Tensor:
    matrix = torch.stack([g.embedding for g in gallery]).to(device)
    return matrix / matrix.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def topk_matches(embeddings: torch.Tensor, gallery: list[GalleryItem], matrix: torch.Tensor, top_k: int) -> list[list[dict[str, Any]]]:
    scores = embeddings.to(matrix.device) @ matrix.T
    indices = torch.argsort(scores, dim=1, descending=True).detach().cpu().tolist()
    scores_cpu = scores.detach().cpu()
    results: list[list[dict[str, Any]]] = []
    for row_number, row_indices in enumerate(indices):
        candidates = []
        seen_children: set[str] = set()
        for index in row_indices:
            item = gallery[index]
            child_key = f"{item.class_name}::{item.child_id}"
            if child_key in seen_children:
                continue
            seen_children.add(child_key)
            value = float(scores_cpu[row_number, index])
            candidates.append(
                {
                    "child_id": item.child_id,
                    "class_name": item.class_name,
                    "similarity": round(value, 4),
                    "image_path": item.image_path,
                    "variant_index": item.variant_index,
                }
            )
            if len(candidates) >= top_k:
                break
        results.append(candidates)
    return results


def confidence_level(similarity: float, margin: float) -> str:
    if similarity >= 0.68 and margin >= 0.045:
        return "high"
    if similarity >= 0.60 and margin >= 0.025:
        return "medium"
    return "low"


def identity_note(level: str) -> str:
    if level == "high":
        return "clothing/body match is relatively stable; suitable for review queue, not automatic parent push"
    if level == "medium":
        return "candidate identity needs teacher confirmation"
    return "weak match; keep anonymous unless supported by face anchor or manual binding"


def sample_frames(video_path: Path, sample_fps: float, max_seconds: float | None) -> list[tuple[int, float, np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    max_frame = frame_count
    if max_seconds:
        max_frame = min(max_frame, int(max_seconds * fps))
    step = max(1, int(round(fps / sample_fps)))
    rows = []
    frame_index = 0
    while frame_index < max_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok:
            break
        rows.append((frame_index, frame_index / fps, frame))
        frame_index += step
    cap.release()
    return rows


def video_shape(video_path: Path) -> tuple[float, int, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 25.0, 0, 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return fps, width, height


def sample_frames_ffmpeg(video_path: Path, sample_fps: float, max_seconds: float | None) -> list[tuple[int, float, np.ndarray]]:
    source_fps, width, height = video_shape(video_path)
    if width <= 0 or height <= 0:
        return sample_frames(video_path, sample_fps, max_seconds)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-hwaccel",
        "cuda",
        "-i",
        str(video_path),
    ]
    if max_seconds:
        cmd += ["-t", f"{max_seconds:.3f}"]
    cmd += [
        "-vf",
        f"fps={sample_fps}",
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    frame_size = width * height * 3
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        rows: list[tuple[int, float, np.ndarray]] = []
        assert proc.stdout is not None
        sample_index = 0
        while True:
            raw = proc.stdout.read(frame_size)
            if len(raw) != frame_size:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
            t = sample_index / sample_fps
            rows.append((int(round(t * source_fps)), t, frame))
            sample_index += 1
        proc.stdout.close()
        proc.wait(timeout=10)
        if rows:
            return rows
    except Exception:
        pass
    return sample_frames(video_path, sample_fps, max_seconds)


def iter_sampled_frame_batches_opencv(
    video_path: Path,
    sample_fps: float,
    max_seconds: float | None,
    batch_size: int,
) -> Iterator[list[tuple[int, float, np.ndarray]]]:
    batch: list[tuple[int, float, np.ndarray]] = []
    for row in sample_frames(video_path, sample_fps, max_seconds):
        batch.append(row)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def iter_sampled_frame_batches_ffmpeg(
    video_path: Path,
    sample_fps: float,
    max_seconds: float | None,
    batch_size: int,
) -> Iterator[list[tuple[int, float, np.ndarray]]]:
    source_fps, width, height = video_shape(video_path)
    if width <= 0 or height <= 0:
        yield from iter_sampled_frame_batches_opencv(video_path, sample_fps, max_seconds, batch_size)
        return

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-hwaccel",
        "cuda",
        "-hwaccel_output_format",
        "cuda",
        "-i",
        str(video_path),
    ]
    if max_seconds:
        cmd += ["-t", f"{max_seconds:.3f}"]
    cmd += [
        "-vf",
        f"fps={sample_fps},hwdownload,format=nv12,format=bgr24",
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    frame_size = width * height * 3
    proc: subprocess.Popen[bytes] | None = None
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdout is not None
        sample_index = 0
        batch: list[tuple[int, float, np.ndarray]] = []
        while True:
            raw = proc.stdout.read(frame_size)
            if len(raw) != frame_size:
                break
            t = sample_index / sample_fps
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
            batch.append((int(round(t * source_fps)), t, frame))
            sample_index += 1
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch
        proc.stdout.close()
        proc.wait(timeout=10)
    except Exception:
        if proc is not None:
            proc.kill()
        yield from iter_sampled_frame_batches_opencv(video_path, sample_fps, max_seconds, batch_size)


def iter_frame_batches(
    video_path: Path,
    sample_fps: float,
    max_seconds: float | None,
    batch_size: int,
    frame_reader: str,
) -> Iterator[list[tuple[int, float, np.ndarray]]]:
    if frame_reader == "ffmpeg":
        yield from iter_sampled_frame_batches_ffmpeg(video_path, sample_fps, max_seconds, batch_size)
    else:
        yield from iter_sampled_frame_batches_opencv(video_path, sample_fps, max_seconds, batch_size)


def scan_video(
    video_path: Path,
    detector: YOLO,
    clip_model,
    preprocess,
    gallery: list[GalleryItem],
    output_dir: Path,
    device: str,
    sample_fps: float,
    max_seconds: float | None,
    yolo_batch: int,
    embed_batch: int,
    imgsz: int,
    conf: float,
    max_height_ratio: float,
    max_area_ratio: float,
    top_k: int,
    frame_reader: str,
    max_snapshots: int,
    gallery_embeddings: torch.Tensor,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    saved_snapshots = 0
    for chunk in iter_frame_batches(video_path, sample_fps, max_seconds, yolo_batch, frame_reader):
        images = [frame for _, _, frame in chunk]
        results = detector.predict(
            images,
            classes=[0],
            conf=conf,
            imgsz=imgsz,
            device=device,
            batch=len(images),
            verbose=False,
        )
        crops: list[np.ndarray] = []
        metas: list[dict[str, Any]] = []
        for (frame_index, t, frame), result in zip(chunk, results):
            h, w = frame.shape[:2]
            frame_area = float(w * h)
            if result.boxes is None:
                continue
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            for det_index, (bbox_arr, det_conf) in enumerate(zip(boxes, confs)):
                x1, y1, x2, y2 = [float(v) for v in bbox_arr]
                height_ratio = (y2 - y1) / max(1.0, float(h))
                area_ratio = (x2 - x1) * (y2 - y1) / frame_area
                if area_ratio < 0.001 or area_ratio > max_area_ratio or height_ratio > max_height_ratio:
                    continue
                crop = crop_bbox(frame, [x1, y1, x2, y2])
                if crop is None:
                    continue
                crops.append(crop)
                metas.append(
                    {
                        "video": str(video_path),
                        "frame_index": int(frame_index),
                        "time_sec": round(float(t), 3),
                        "det_index": int(det_index),
                        "det_conf": round(float(det_conf), 4),
                        "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                        "_frame": frame,
                    }
                )
        if not crops:
            continue
        embeddings = embed_images(clip_model, preprocess, crops, device, embed_batch)
        batch_matches = topk_matches(embeddings, gallery, gallery_embeddings, top_k)
        for idx, (meta, top) in enumerate(zip(metas, batch_matches)):
            best = top[0]
            second_similarity = float(top[1]["similarity"]) if len(top) > 1 else 0.0
            margin = round(float(best["similarity"]) - second_similarity, 4)
            level = confidence_level(float(best["similarity"]), margin)
            label = f"{best['child_id']} {best['similarity']:.2f}"
            snap = ""
            if saved_snapshots < max_snapshots:
                safe = f"{video_path.stem}_{int(meta['time_sec']*1000):08d}_{idx}_{best['child_id']}.jpg"
                snap_path = output_dir / "snapshots" / safe
                imwrite_unicode(snap_path, draw_detection(meta["_frame"], meta["bbox"], label))
                snap = str(snap_path)
                saved_snapshots += 1
            meta.pop("_frame", None)
            meta.update(
                {
                    "best_child": best["child_id"],
                    "best_class": best["class_name"],
                    "best_similarity": best["similarity"],
                    "best_margin": margin,
                    "confidence_level": level,
                    "identity_note": identity_note(level),
                    "top_candidates": top,
                    "snapshot": snap,
                }
            )
            rows.append(meta)
    return rows


def write_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    fields = [
        "video",
        "time_sec",
        "frame_index",
        "det_index",
        "det_conf",
        "bbox",
        "best_child",
        "best_class",
        "best_similarity",
        "best_margin",
        "confidence_level",
        "identity_note",
        "top_candidates",
        "snapshot",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def write_identity_summary(rows: list[dict[str, Any]], output_path: Path) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row.get("video", "")), str(row.get("best_child", ""))), []).append(row)

    summaries: list[dict[str, Any]] = []
    for (video, child), items in grouped.items():
        similarities = np.array([float(item.get("best_similarity") or 0.0) for item in items], dtype=np.float32)
        margins = np.array([float(item.get("best_margin") or 0.0) for item in items], dtype=np.float32)
        high_count = sum(1 for item in items if item.get("confidence_level") == "high")
        medium_count = sum(1 for item in items if item.get("confidence_level") == "medium")
        best_item = max(items, key=lambda item: float(item.get("best_similarity") or 0.0))
        stability = (high_count * 1.0 + medium_count * 0.45) / max(1, len(items))
        summaries.append(
            {
                "video": video,
                "best_child": child,
                "best_class": best_item.get("best_class", ""),
                "detections": len(items),
                "high_count": high_count,
                "medium_count": medium_count,
                "mean_similarity": round(float(similarities.mean()), 4),
                "p90_similarity": round(float(np.percentile(similarities, 90)), 4),
                "mean_margin": round(float(margins.mean()), 4),
                "p90_margin": round(float(np.percentile(margins, 90)), 4),
                "stability_score": round(float(stability), 4),
                "best_similarity": best_item.get("best_similarity", ""),
                "best_margin": best_item.get("best_margin", ""),
                "best_time_sec": best_item.get("time_sec", ""),
                "best_bbox": best_item.get("bbox", ""),
                "best_snapshot": best_item.get("snapshot", ""),
            }
        )
    summaries.sort(key=lambda item: (item["video"], -float(item["stability_score"]), -int(item["detections"])))

    fields = [
        "video",
        "best_child",
        "best_class",
        "detections",
        "high_count",
        "medium_count",
        "mean_similarity",
        "p90_similarity",
        "mean_margin",
        "p90_margin",
        "stability_score",
        "best_similarity",
        "best_margin",
        "best_time_sec",
        "best_bbox",
        "best_snapshot",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in summaries:
            writer.writerow(row)
    return summaries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe clothing/body visual matching with CLIP embeddings.")
    parser.add_argument("--face-dir", required=True, type=Path)
    parser.add_argument("--video-dir", required=True, type=Path)
    parser.add_argument("--output", default=Path("outputs/visual_reid_probe"), type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sample-fps", default=0.2, type=float)
    parser.add_argument("--max-seconds", default=None, type=float)
    parser.add_argument("--limit-videos", default=None, type=int)
    parser.add_argument("--num-shards", default=1, type=int)
    parser.add_argument("--shard-index", default=0, type=int)
    parser.add_argument("--yolo-model", default="yolov8n.pt")
    parser.add_argument("--yolo-batch", default=24, type=int)
    parser.add_argument("--embed-batch", default=64, type=int)
    parser.add_argument("--imgsz", default=960, type=int)
    parser.add_argument("--conf", default=0.22, type=float)
    parser.add_argument("--max-height-ratio", default=0.34, type=float)
    parser.add_argument("--max-area-ratio", default=0.038, type=float)
    parser.add_argument("--top-k", default=5, type=int)
    parser.add_argument("--frame-reader", default="ffmpeg", choices=["ffmpeg", "opencv_seek"])
    parser.add_argument("--max-snapshots-per-video", default=80, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu"
    print(f"using device={device}")
    clip_model, preprocess = load_clip(device)
    gallery = build_gallery(args.face_dir, clip_model, preprocess, device, args.embed_batch)
    if not gallery:
        raise SystemExit("No gallery images loaded")
    detector = YOLO(args.yolo_model)
    gallery_embeddings = gallery_matrix(gallery, device)
    videos = find_files(args.video_dir, VIDEO_EXTENSIONS)
    if args.num_shards > 1:
        videos = [video for i, video in enumerate(videos) if i % args.num_shards == args.shard_index]
    if args.limit_videos:
        videos = videos[: args.limit_videos]
    all_rows: list[dict[str, Any]] = []
    for index, video in enumerate(videos, start=1):
        print(f"[{index}/{len(videos)}] visual reid scan {video}")
        all_rows.extend(
            scan_video(
                video_path=video,
                detector=detector,
                clip_model=clip_model,
                preprocess=preprocess,
                gallery=gallery,
                output_dir=args.output,
                device=device,
                sample_fps=args.sample_fps,
                max_seconds=args.max_seconds,
                yolo_batch=args.yolo_batch,
                embed_batch=args.embed_batch,
                imgsz=args.imgsz,
                conf=args.conf,
                max_height_ratio=args.max_height_ratio,
                max_area_ratio=args.max_area_ratio,
                top_k=args.top_k,
                frame_reader=args.frame_reader,
                max_snapshots=args.max_snapshots_per_video,
                gallery_embeddings=gallery_embeddings,
            )
        )
    write_csv(all_rows, args.output / "visual_matches.csv")
    identity_summaries = write_identity_summary(all_rows, args.output / "identity_summary.csv")
    output_path = args.output
    summary = {
        "gallery_count": len(gallery),
        "videos_scanned": len(videos),
        "detections": len(all_rows),
        "identity_summary_count": len(identity_summaries),
        "device": device,
        "settings": {
            "face_dir": str(args.face_dir),
            "video_dir": str(args.video_dir),
            "output": str(args.output),
            "device": args.device,
            "sample_fps": args.sample_fps,
            "max_seconds": args.max_seconds,
            "limit_videos": args.limit_videos,
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
            "yolo_model": args.yolo_model,
            "yolo_batch": args.yolo_batch,
            "embed_batch": args.embed_batch,
            "imgsz": args.imgsz,
            "conf": args.conf,
            "max_height_ratio": args.max_height_ratio,
            "max_area_ratio": args.max_area_ratio,
            "top_k": args.top_k,
            "frame_reader": args.frame_reader,
            "max_snapshots_per_video": args.max_snapshots_per_video,
        },
    }
    (output_path / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

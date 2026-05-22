from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from identity_features import MultiFeatureExtractor, cosine_matrix
from track_reid_identity import child_scores_for_crop, load_gallery
from video_quality import AccurateFrameReader, crop_bbox


def basename(path: str) -> str:
    return Path(str(path)).name


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def parse_bbox(value: str) -> list[float] | None:
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return None
    if not isinstance(parsed, list) or len(parsed) != 4:
        return None
    return [float(v) for v in parsed]


def bbox_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def bbox_center_distance_ratio(a: list[float], b: list[float]) -> float:
    acx, acy = (a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0
    bcx, bcy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    diag = math.hypot(a[2] - a[0], a[3] - a[1])
    return math.hypot(acx - bcx, acy - bcy) / max(1.0, diag)


def target_match_score(target_bbox: list[float], candidate_bbox: list[float]) -> float:
    iou = bbox_iou(target_bbox, candidate_bbox)
    if iou >= 0.20:
        return iou
    distance = bbox_center_distance_ratio(target_bbox, candidate_bbox)
    if distance <= 0.35:
        return max(0.05, 0.20 - distance * 0.35)
    return 0.0


def selected_child_rank(scores: list[dict[str, Any]], child_key: str) -> tuple[int | None, float]:
    if not child_key:
        return None, 0.0
    for index, score in enumerate(scores, start=1):
        if score.get("child_key") == child_key:
            return index, float(score.get("similarity") or 0.0)
    return None, 0.0


def choose_alternative(
    boxes: list[dict[str, Any]],
    target_box: dict[str, Any] | None,
    min_similarity: float,
    min_delta: float,
) -> dict[str, Any]:
    selected_boxes = [
        box
        for box in boxes
        if box.get("selected_child_rank") == 1 and float(box.get("selected_child_similarity") or 0.0) >= min_similarity
    ]
    if not selected_boxes:
        return {}
    selected_boxes.sort(
        key=lambda box: (
            float(box.get("selected_child_similarity") or 0.0),
            float(box.get("margin") or 0.0),
            float(box.get("det_conf") or 0.0),
        ),
        reverse=True,
    )
    best = selected_boxes[0]
    if target_box and best.get("is_target_match"):
        return {}
    target_similarity = float(target_box.get("selected_child_similarity") or 0.0) if target_box else 0.0
    if target_box and float(best.get("selected_child_similarity") or 0.0) < target_similarity + min_delta:
        return {}
    return best


def audit_moment(
    moment: dict[str, str],
    frame: np.ndarray,
    detections: list[dict[str, Any]],
    gallery: dict[str, Any],
    extractor: MultiFeatureExtractor,
    args: argparse.Namespace,
) -> dict[str, Any]:
    frame_height, frame_width = frame.shape[:2]
    target_bbox = parse_bbox(moment.get("target_bbox", ""))
    selected_key = moment.get("identity_debug_child_key") or ""
    if moment.get("identity_candidate") and moment.get("identity_class"):
        selected_key = f"{moment.get('identity_class')}::{moment.get('identity_candidate')}"
    crops: list[np.ndarray] = []
    kept: list[dict[str, Any]] = []
    for detection in detections:
        crop = crop_bbox(frame, tuple(detection["bbox"]), pad_ratio=args.crop_pad_ratio)
        if crop is None or crop.shape[0] < args.min_crop_size or crop.shape[1] < args.min_crop_size:
            continue
        crops.append(crop)
        kept.append(detection)

    if crops:
        features = extractor.encode(crops, batch_size=args.embed_batch).features
        sim_matrix = cosine_matrix(features, gallery["features"])
    else:
        sim_matrix = np.zeros((0, gallery["features"].shape[0]), dtype=np.float32)

    boxes: list[dict[str, Any]] = []
    target_box: dict[str, Any] | None = None
    for index, detection in enumerate(kept):
        scores = child_scores_for_crop(sim_matrix[index], gallery)
        top = scores[0] if scores else {}
        second = scores[1] if len(scores) > 1 else {}
        rank, selected_similarity = selected_child_rank(scores, selected_key)
        margin = float(top.get("similarity") or 0.0) - float(second.get("similarity") or 0.0)
        target_match = target_match_score(target_bbox, detection["bbox"]) if target_bbox else 0.0
        box = {
            "bbox": [round(float(v), 2) for v in detection["bbox"]],
            "det_conf": round(float(detection.get("det_conf") or 0.0), 4),
            "top_child_name": top.get("child_name", ""),
            "top_child_key": top.get("child_key", ""),
            "top_similarity": round(float(top.get("similarity") or 0.0), 4),
            "second_child_key": second.get("child_key", ""),
            "second_similarity": round(float(second.get("similarity") or 0.0), 4),
            "margin": round(float(margin), 4),
            "selected_child_rank": rank or "",
            "selected_child_similarity": round(float(selected_similarity), 4),
            "target_match_score": round(float(target_match), 4),
            "is_target_match": target_match >= args.target_match_threshold,
        }
        if box["is_target_match"] and (target_box is None or target_match > float(target_box.get("target_match_score") or 0.0)):
            target_box = box
        boxes.append(box)

    alternative = choose_alternative(boxes, target_box, args.min_alternative_similarity, args.min_alternative_delta)
    target_bbox_identity_match = bool(target_box and target_box.get("selected_child_rank") == 1)
    if alternative:
        alternative_reason = (
            "same-frame selected child candidate is outside target_bbox; "
            f"selected_similarity={alternative.get('selected_child_similarity')}, "
            f"target_similarity={target_box.get('selected_child_similarity') if target_box else 0.0}"
        )
    elif selected_key and not target_bbox_identity_match:
        alternative_reason = "selected child is not strongly supported by the target_bbox in same-frame audit"
    else:
        alternative_reason = ""

    return {
        "video": moment.get("video", ""),
        "video_name": basename(moment.get("video", "")),
        "person_cluster_id": moment.get("person_cluster_id", ""),
        "start_sec": moment.get("start_sec", ""),
        "target_time_sec": moment.get("target_time_sec", ""),
        "selected_child_key": selected_key,
        "same_frame_frame_width": frame_width,
        "same_frame_frame_height": frame_height,
        "same_frame_box_count": len(boxes),
        "target_bbox_identity_match": target_bbox_identity_match,
        "target_box_selected_rank": target_box.get("selected_child_rank", "") if target_box else "",
        "target_box_selected_similarity": target_box.get("selected_child_similarity", "") if target_box else "",
        "alternative_bbox": alternative.get("bbox", ""),
        "alternative_child_key": alternative.get("top_child_key", ""),
        "alternative_similarity": alternative.get("selected_child_similarity", ""),
        "alternative_margin": alternative.get("margin", ""),
        "alternative_reason": alternative_reason,
        "same_frame_audit_json": json.dumps(boxes, ensure_ascii=False, separators=(",", ":")),
    }


def detect_people(model: Any, frame: np.ndarray, args: argparse.Namespace) -> list[dict[str, Any]]:
    result = model.predict(
        frame,
        conf=args.det_conf,
        imgsz=args.det_imgsz,
        classes=[0],
        verbose=False,
        device=args.yolo_device,
    )[0]
    detections: list[dict[str, Any]] = []
    for box in result.boxes:
        bbox = [float(v) for v in box.xyxy[0].tolist()]
        x1, y1, x2, y2 = bbox
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append({"bbox": bbox, "det_conf": float(box.conf[0])})
    return detections


def run_audit(moments: list[dict[str, str]], gallery: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    from ultralytics import YOLO

    model_path = args.yolo_model if args.yolo_model.exists() else "yolov8n.pt"
    model = YOLO(str(model_path))
    extractor = MultiFeatureExtractor(device=args.device, deep_backend=args.deep_backend)
    rows: list[dict[str, Any]] = []
    frame_cache: dict[tuple[str, float], tuple[np.ndarray, list[dict[str, Any]]]] = {}
    for index, moment in enumerate(moments, start=1):
        video_path = Path(moment.get("video", ""))
        target_time = float(moment.get("target_time_sec") or 0.0)
        cache_key = (str(video_path), round(target_time, 3))
        if cache_key not in frame_cache:
            with AccurateFrameReader(video_path) as reader:
                frame, _, _ = reader.read_valid_near(target_time)
            if frame is None:
                rows.append(
                    {
                        "video": moment.get("video", ""),
                        "video_name": basename(moment.get("video", "")),
                        "person_cluster_id": moment.get("person_cluster_id", ""),
                        "start_sec": moment.get("start_sec", ""),
                        "target_time_sec": moment.get("target_time_sec", ""),
                        "same_frame_frame_width": "",
                        "same_frame_frame_height": "",
                        "same_frame_box_count": 0,
                        "target_bbox_identity_match": False,
                        "alternative_reason": "frame read failed",
                        "same_frame_audit_json": "[]",
                    }
                )
                continue
            frame_cache[cache_key] = (frame, detect_people(model, frame, args))
        frame, detections = frame_cache[cache_key]
        rows.append(audit_moment(moment, frame, detections, gallery, extractor, args))
        if index % 20 == 0:
            print(f"audited moments {index}/{len(moments)}")
    return rows


def audit_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (basename(str(row.get("video", "") or row.get("video_name", ""))), str(row.get("person_cluster_id", "")), str(row.get("start_sec", "")))


def merge_audit_fields(moments: list[dict[str, str]], audits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    audit_by_key = {audit_key(row): row for row in audits}
    fields = [
        "same_frame_frame_width",
        "same_frame_frame_height",
        "same_frame_box_count",
        "target_bbox_identity_match",
        "target_box_selected_rank",
        "target_box_selected_similarity",
        "alternative_bbox",
        "alternative_child_key",
        "alternative_similarity",
        "alternative_margin",
        "alternative_reason",
        "same_frame_audit_json",
    ]
    merged: list[dict[str, Any]] = []
    for moment in moments:
        updated = dict(moment)
        audit = audit_by_key.get(audit_key(moment), {})
        for field in fields:
            updated[field] = audit.get(field, "")
        merged.append(updated)
    return merged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit every moment frame against all same-frame child candidates.")
    parser.add_argument("--moments", required=True, type=Path)
    parser.add_argument("--gallery", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--merged-output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--deep-backend", default="none", choices=["open_clip", "dinov2", "auto", "none"])
    parser.add_argument("--embed-batch", default=128, type=int)
    parser.add_argument("--yolo-model", default=Path("yolov8n.pt"), type=Path)
    parser.add_argument("--yolo-device", default="cpu")
    parser.add_argument("--det-conf", default=0.18, type=float)
    parser.add_argument("--det-imgsz", default=960, type=int)
    parser.add_argument("--crop-pad-ratio", default=0.08, type=float)
    parser.add_argument("--min-crop-size", default=18, type=int)
    parser.add_argument("--target-match-threshold", default=0.20, type=float)
    parser.add_argument("--min-alternative-similarity", default=0.62, type=float)
    parser.add_argument("--min-alternative-delta", default=0.03, type=float)
    parser.add_argument("--gallery-crop-types", default="upper_body,torso,full_visible_body,clothing_only")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    moments = read_csv(args.moments)
    allowed = {item.strip() for item in args.gallery_crop_types.split(",") if item.strip()}
    gallery = load_gallery(args.gallery, allowed_crop_types=allowed or None)
    audits = run_audit(moments, gallery, args)
    audit_fields = [
        "video",
        "video_name",
        "person_cluster_id",
        "start_sec",
        "target_time_sec",
        "selected_child_key",
        "same_frame_frame_width",
        "same_frame_frame_height",
        "same_frame_box_count",
        "target_bbox_identity_match",
        "target_box_selected_rank",
        "target_box_selected_similarity",
        "alternative_bbox",
        "alternative_child_key",
        "alternative_similarity",
        "alternative_margin",
        "alternative_reason",
        "same_frame_audit_json",
    ]
    write_csv(args.output, audits, audit_fields)
    if args.merged_output:
        merged = merge_audit_fields(moments, audits)
        fields = list(moments[0].keys()) if moments else []
        for field in audit_fields:
            if field not in fields and field not in {"video", "video_name", "person_cluster_id", "start_sec", "target_time_sec", "selected_child_key"}:
                fields.append(field)
        write_csv(args.merged_output, merged, fields)
    summary = {
        "moments": len(moments),
        "audits": len(audits),
        "alternatives": sum(1 for row in audits if row.get("alternative_bbox")),
        "elapsed_sec": round(time.perf_counter() - started, 3),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

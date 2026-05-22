from __future__ import annotations

import argparse
import ast
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from identity_features import crop_bbox, find_images, imread_unicode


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
    rows: list[dict[str, Any]] = []
    for image_path in find_images(face_dir):
        image = imread_unicode(image_path)
        if image is None:
            continue
        face = largest_face(app.get(image))
        if face is None:
            continue
        child_name = parse_child_name(image_path)
        embedding = normalize(face.embedding)
        by_child[child_name].append(embedding)
        rows.append(
            {
                "child_name": child_name,
                "source_photo": str(image_path),
                "face_det_score": round(float(face.det_score), 4),
            }
        )
    if not by_child:
        raise SystemExit(f"No usable faces found under {face_dir}")
    children = sorted(by_child)
    embeddings = np.stack([normalize(np.mean(by_child[child], axis=0)) for child in children], axis=0)
    return {"children": children, "embeddings": embeddings, "rows": rows}


def moment_face_embeddings(moment: dict[str, str], app: Any, min_crop_edge: int) -> tuple[list[dict[str, Any]], str]:
    thumbnail = Path(moment.get("thumbnail", ""))
    bbox = parse_bbox(moment.get("target_bbox", ""))
    if not thumbnail.exists():
        return [], "missing_thumbnail"
    image = imread_unicode(thumbnail)
    if image is None:
        return [], "thumbnail_read_failed"

    found: list[dict[str, Any]] = []
    for face in app.get(image):
        found.append(
            {
                "embedding": normalize(face.embedding),
                "det_score": float(face.det_score),
                "bbox": [round(float(v), 2) for v in face.bbox.tolist()],
                "source": "full_frame",
            }
        )

    if bbox is not None:
        crop = crop_bbox(image, tuple(bbox), pad_ratio=0.42)
        if crop is not None:
            h, w = crop.shape[:2]
            if min(h, w) < min_crop_edge:
                scale = min_crop_edge / max(1, min(h, w))
                crop = cv2.resize(crop, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
            for face in app.get(crop):
                found.append(
                    {
                        "embedding": normalize(face.embedding),
                        "det_score": float(face.det_score),
                        "bbox": [round(float(v), 2) for v in face.bbox.tolist()],
                        "source": "target_crop",
                    }
                )
    if not found:
        return [], "face_not_detected"
    return found, ""


def confidence_for(score: float, margin: float) -> str:
    if score >= 0.26 and margin >= 0.040:
        return "high"
    if score >= 0.18 and margin >= 0.020:
        return "medium"
    return "low"


def rank_child_moments(
    moments: list[dict[str, str]],
    gallery: dict[str, Any],
    app: Any,
    per_child: int,
    min_gap_sec: float,
    min_crop_edge: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    children = gallery["children"]
    gallery_embeddings = gallery["embeddings"]
    child_scores: dict[str, list[dict[str, Any]]] = {child: [] for child in children}
    audit_rows: list[dict[str, Any]] = []

    for index, moment in enumerate(moments, start=1):
        faces, reason = moment_face_embeddings(moment, app, min_crop_edge)
        if not faces:
            audit_rows.append({**moment, "face_detected": False, "face_reason": reason})
            continue
        face_similarity_rows: list[dict[str, Any]] = []
        for face in faces:
            similarities = gallery_embeddings @ face["embedding"]
            order = np.argsort(similarities)[::-1]
            top_score = float(similarities[order[0]])
            second_score = float(similarities[order[1]]) if len(order) > 1 else 0.0
            top_child = children[int(order[0])]
            face_similarity_rows.append(
                {
                    "similarities": similarities,
                    "top_score": top_score,
                    "top_child": top_child,
                    "margin": top_score - second_score,
                    **{k: v for k, v in face.items() if k != "embedding"},
                }
            )
        audit_best = max(face_similarity_rows, key=lambda item: (item["top_score"], item["margin"]))
        audit_rows.append(
            {
                **moment,
                "face_detected": True,
                "face_count": len(faces),
                "face_det_score": round(float(audit_best["det_score"]), 4),
                "top_child_name": audit_best["top_child"],
                "top_face_similarity": round(float(audit_best["top_score"]), 4),
                "top_face_margin": round(float(audit_best["margin"]), 4),
                "top_face_source": audit_best["source"],
                "top_face_bbox": audit_best["bbox"],
            }
        )
        for child_index, child in enumerate(children):
            best_for_child = max(face_similarity_rows, key=lambda item: float(item["similarities"][child_index]))
            similarities = best_for_child["similarities"]
            score = float(similarities[child_index])
            rival = max(float(s) for i, s in enumerate(similarities) if i != child_index)
            margin = score - rival
            child_scores[child].append(
                {
                    "child_name": child,
                    "video": moment.get("video", ""),
                    "video_name": Path(moment.get("video", "")).name,
                    "person_cluster_id": moment.get("person_cluster_id", ""),
                    "start_sec": moment.get("start_sec", ""),
                    "end_sec": moment.get("end_sec", ""),
                    "target_time_sec": moment.get("target_time_sec", ""),
                    "thumbnail": moment.get("thumbnail", ""),
                    "clip": moment.get("clip", ""),
                    "face_similarity": round(score, 4),
                    "face_margin": round(margin, 4),
                    "face_det_score": round(float(best_for_child["det_score"]), 4),
                    "face_source": best_for_child["source"],
                    "face_bbox": best_for_child["bbox"],
                    "confidence": confidence_for(score, margin),
                    "evidence": f"face_similarity={score:.3f}, margin={margin:.3f}, face_top_child={best_for_child['top_child']}",
                }
            )
        if index % 25 == 0:
            print(f"processed moments {index}/{len(moments)}")

    selected: list[dict[str, Any]] = []
    for child, rows in child_scores.items():
        used: list[tuple[str, float]] = []
        for row in sorted(rows, key=lambda item: (float(item["face_similarity"]), float(item["face_margin"])), reverse=True):
            start = float(row.get("start_sec") or 0.0)
            video = str(row.get("video_name") or "")
            if any(video == used_video and abs(start - used_start) < min_gap_sec for used_video, used_start in used):
                continue
            selected.append(row)
            used.append((video, start))
            if len(used) >= per_child:
                break
    return selected, audit_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build per-child 5/19 candidate moments using face retrieval.")
    parser.add_argument("--moments", required=True, type=Path)
    parser.add_argument("--face-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--det-size", default=640, type=int)
    parser.add_argument("--per-child", default=3, type=int)
    parser.add_argument("--min-gap-sec", default=20.0, type=float)
    parser.add_argument("--min-crop-edge", default=320, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    app = make_face_app(args.device, args.det_size)
    gallery = build_face_gallery(args.face_dir, app)
    moments = read_csv(args.moments)
    selected, audits = rank_child_moments(
        moments=moments,
        gallery=gallery,
        app=app,
        per_child=args.per_child,
        min_gap_sec=args.min_gap_sec,
        min_crop_edge=args.min_crop_edge,
    )
    fields = [
        "child_name",
        "confidence",
        "face_similarity",
        "face_margin",
        "face_det_score",
        "face_source",
        "face_bbox",
        "video_name",
        "video",
        "person_cluster_id",
        "start_sec",
        "end_sec",
        "target_time_sec",
        "thumbnail",
        "clip",
        "evidence",
    ]
    write_csv(args.output / "child_moment_matches.csv", selected, fields)
    audit_fields = list(audits[0].keys()) if audits else []
    write_csv(args.output / "face_moment_audit.csv", audits, audit_fields)
    confidence_counts = {
        level: sum(1 for row in selected if row["confidence"] == level)
        for level in ["high", "medium", "low"]
    }
    summary = {
        "moments": len(moments),
        "children": len(gallery["children"]),
        "selected_matches": len(selected),
        "per_child": args.per_child,
        "face_detected_moments": sum(1 for row in audits if row.get("face_detected")),
        "confidence_counts": confidence_counts,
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

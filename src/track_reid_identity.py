from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from identity_features import (
    MultiFeatureExtractor,
    bbox_area_ratio,
    bbox_height_ratio,
    clothing_attributes,
    clothing_color_distance,
    cosine_matrix,
    crop_bbox,
    crop_quality,
    imread_unicode,
    imwrite_unicode,
)
from video_quality import AccurateFrameReader, frame_quality


ATTR_FIELDS = [
    "attr_white",
    "attr_black",
    "attr_gray",
    "attr_red",
    "attr_orange",
    "attr_yellow",
    "attr_green",
    "attr_cyan",
    "attr_blue",
    "attr_purple",
    "attr_pink",
    "dominant_color",
    "mean_saturation",
    "mean_value",
    "stripe_score",
    "stripe_periodicity",
    "stripe_edge_density",
    "bw_balance",
]

QUALITY_FIELDS = ["quality_score", "sharpness", "contrast", "edge_density", "saturation", "visible_ratio"]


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


def parse_list(value: str) -> list[float] | None:
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return None
    if not isinstance(parsed, list) or len(parsed) != 4:
        return None
    return [float(v) for v in parsed]


def load_gallery(gallery_dir: Path, allowed_crop_types: set[str] | None = None) -> dict[str, Any]:
    npz_path = gallery_dir / "identity_gallery_features.npz"
    if not npz_path.exists():
        raise SystemExit(f"Missing gallery feature file: {npz_path}")
    data = np.load(npz_path, allow_pickle=True)
    raw_features = data["features"].astype(np.float32)
    raw_crop_types = data["crop_types"].astype(str).tolist()
    indices = [
        index
        for index, crop_type in enumerate(raw_crop_types)
        if allowed_crop_types is None or crop_type in allowed_crop_types
    ]
    if not indices:
        raise SystemExit("No gallery items left after --gallery-crop-types filtering")
    features = raw_features[indices]
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    features = features / np.maximum(norms, 1e-6)
    gallery: dict[str, Any] = {
        "features": features,
        "child_keys": [data["child_keys"].astype(str).tolist()[i] for i in indices],
        "class_names": [data["class_names"].astype(str).tolist()[i] for i in indices],
        "child_names": [data["child_names"].astype(str).tolist()[i] for i in indices],
        "crop_types": [data["crop_types"].astype(str).tolist()[i] for i in indices],
        "crop_paths": [data["crop_paths"].astype(str).tolist()[i] for i in indices],
    }
    for field in ATTR_FIELDS + QUALITY_FIELDS:
        if field in data.files:
            gallery[field] = data[field].astype(np.float32)[indices]
        else:
            gallery[field] = np.zeros((len(indices),), dtype=np.float32)
    return gallery


def video_info(video_path: Path) -> tuple[float, int, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 25.0, 0, 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return float(fps), width, height


def extract_frame(video_path: Path, time_sec: float) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, time_sec) * 1000.0)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def extract_frame_from_cap(cap: cv2.VideoCapture, time_sec: float) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, time_sec) * 1000.0)
    ok, frame = cap.read()
    return frame if ok else None


def group_moments(rows: list[dict[str, str]]) -> dict[tuple[str, str], list[dict[str, str]]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = (basename(row.get("video", "")), row.get("person_cluster_id") or row.get("track_id") or "")
        grouped[key].append(row)
    return grouped


def select_track_samples(rows: list[dict[str, str]], max_crops: int) -> list[dict[str, str]]:
    ordered = sorted(rows, key=lambda row: (float(row.get("score") or 0.0), float(row.get("duration_sec") or 0.0)), reverse=True)
    selected: list[dict[str, str]] = []
    used_times: list[float] = []
    for row in ordered:
        t = float(row.get("target_time_sec") or ((float(row.get("start_sec") or 0.0) + float(row.get("end_sec") or 0.0)) / 2.0))
        if any(abs(t - used) < 1.0 for used in used_times):
            continue
        selected.append(row)
        used_times.append(t)
        if len(selected) >= max_crops:
            break
    if len(selected) < min(max_crops, len(rows)):
        for row in ordered:
            if row in selected:
                continue
            selected.append(row)
            if len(selected) >= max_crops:
                break
    return selected


def temporal_offsets(value: str) -> list[float]:
    offsets: list[float] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        offsets.append(float(part))
    return offsets or [0.0]


def adult_filter_reason(bbox: list[float], width: int, height: int, max_height_ratio: float, max_area_ratio: float) -> str:
    h_ratio = bbox_height_ratio(bbox, height)
    a_ratio = bbox_area_ratio(bbox, width, height)
    if h_ratio > max_height_ratio:
        return f"adult_like_height_ratio={h_ratio:.3f}>{max_height_ratio:.3f}"
    if a_ratio > max_area_ratio:
        return f"adult_like_area_ratio={a_ratio:.4f}>{max_area_ratio:.4f}"
    return ""


def frame_from_thumbnail(sample: dict[str, str]) -> np.ndarray | None:
    thumbnail = sample.get("thumbnail") or ""
    if not thumbnail:
        return None
    path = Path(thumbnail)
    if not path.exists():
        return None
    return imread_unicode(path)


def child_scores_for_crop(similarities: np.ndarray, gallery: dict[str, Any]) -> list[dict[str, Any]]:
    best_by_child: dict[str, dict[str, Any]] = {}
    for index, score in enumerate(similarities.tolist()):
        child_key = gallery["child_keys"][index]
        item = best_by_child.get(child_key)
        if item is None or score > item["similarity"]:
            best_by_child[child_key] = {
                "gallery_index": index,
                "child_key": child_key,
                "class_name": gallery["class_names"][index],
                "child_name": gallery["child_names"][index],
                "crop_type": gallery["crop_types"][index],
                "similarity": float(score),
            }
    return sorted(best_by_child.values(), key=lambda item: item["similarity"], reverse=True)


def gallery_attrs(gallery: dict[str, Any], index: int) -> dict[str, float]:
    return {field: float(gallery[field][index]) for field in ATTR_FIELDS + QUALITY_FIELDS}


def clothing_attribute_check(crop_attrs: dict[str, float], gallery_item_attrs: dict[str, float], args: argparse.Namespace) -> dict[str, Any]:
    color_distance = clothing_color_distance(crop_attrs, gallery_item_attrs)
    crop_stripe = float(crop_attrs.get("stripe_score", 0.0))
    gallery_stripe = float(gallery_item_attrs.get("stripe_score", 0.0))
    crop_quality_score = float(crop_attrs.get("quality_score", 0.0))
    reasons: list[str] = []
    pass_check = True
    if crop_quality_score < args.min_crop_quality:
        pass_check = False
        reasons.append(f"crop_quality {crop_quality_score:.2f}<{args.min_crop_quality:.2f}")
    if color_distance > args.max_color_distance:
        pass_check = False
        reasons.append(f"color_distance {color_distance:.2f}>{args.max_color_distance:.2f}")
    if gallery_stripe >= args.stripe_gallery_threshold and crop_stripe < args.min_stripe_crop_score:
        pass_check = False
        reasons.append(f"stripe_missing gallery={gallery_stripe:.2f} crop={crop_stripe:.2f}")
    return {
        "attribute_pass": pass_check,
        "color_distance": round(float(color_distance), 4),
        "crop_quality": round(crop_quality_score, 4),
        "crop_stripe_score": round(crop_stripe, 4),
        "gallery_stripe_score": round(gallery_stripe, 4),
        "attribute_reason": "; ".join(reasons) if reasons else "clothing attributes consistent",
    }


def summarize_track(
    video_name: str,
    cluster_id: str,
    rows: list[dict[str, str]],
    crop_matches: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    if not crop_matches:
        return {
            "video": rows[0].get("video", "") if rows else video_name,
            "video_name": video_name,
            "person_cluster_id": cluster_id,
            "track_id": rows[0].get("track_id", "") if rows else "",
            "child_name": "",
            "class_name": "",
            "child_key": "",
            "confidence": "low",
            "score": 0.0,
            "margin": 0.0,
            "votes": 0,
            "vote_ratio": 0.0,
            "crop_count": 0,
            "conflict_count": 0,
            "time_start_sec": min((float(r.get("start_sec") or 0.0) for r in rows), default=0.0),
            "time_end_sec": max((float(r.get("end_sec") or 0.0) for r in rows), default=0.0),
            "evidence": "No usable child crops after adult/quality filtering.",
            "method": "track_multi_crop_reid",
        }

    top_keys = [match["top_child_key"] for match in crop_matches]
    counts = Counter(top_keys)
    child_key, votes = counts.most_common(1)[0]
    relevant = [match for match in crop_matches if match["top_child_key"] == child_key]
    first = relevant[0]
    similarities = np.array([float(match["top_similarity"]) for match in relevant], dtype=np.float32)
    margins = np.array([float(match["margin"]) for match in relevant], dtype=np.float32)
    all_margins = np.array([float(match["margin"]) for match in crop_matches], dtype=np.float32)
    vote_ratio = votes / max(1, len(crop_matches))
    mean_sim = float(similarities.mean())
    p90_sim = float(np.percentile(similarities, 90))
    mean_margin = float(margins.mean())
    p50_margin = float(np.percentile(all_margins, 50))
    quality_pass_count = sum(1 for match in relevant if float(match.get("crop_quality") or 0.0) >= args.min_crop_quality)
    attribute_pass_count = sum(1 for match in relevant if str(match.get("attribute_pass", "")).lower() == "true")
    attribute_pass_ratio = attribute_pass_count / max(1, votes)
    stripe_required_count = sum(
        1 for match in relevant if float(match.get("gallery_stripe_score") or 0.0) >= args.stripe_gallery_threshold
    )
    stripe_match_count = sum(
        1
        for match in relevant
        if float(match.get("gallery_stripe_score") or 0.0) < args.stripe_gallery_threshold
        or float(match.get("crop_stripe_score") or 0.0) >= args.min_stripe_crop_score
    )
    stripe_match_ratio = stripe_match_count / max(1, votes)
    color_distance_mean = float(np.mean([float(match.get("color_distance") or 0.0) for match in relevant]))
    score = (0.45 * vote_ratio) + (0.35 * mean_sim) + (0.20 * max(0.0, mean_margin * 6.0))

    confidence = "low"
    if (
        votes >= args.min_votes
        and vote_ratio >= args.min_vote_ratio
        and mean_sim >= args.min_mean_similarity
        and p90_sim >= args.min_p90_similarity
        and mean_margin >= args.min_mean_margin
        and p50_margin >= args.min_median_margin
        and quality_pass_count >= args.min_quality_pass_crops
        and attribute_pass_count >= args.min_attribute_pass_crops
        and attribute_pass_ratio >= args.min_attribute_pass_ratio
        and (stripe_required_count == 0 or stripe_match_ratio >= args.min_stripe_match_ratio)
    ):
        confidence = "high"
    elif (
        votes >= max(3, args.min_votes - 2)
        and vote_ratio >= 0.45
        and mean_sim >= args.min_mean_similarity - 0.04
        and attribute_pass_count >= max(1, args.min_attribute_pass_crops - 1)
    ):
        confidence = "medium"

    crop_type_counts = Counter(match["top_crop_type"] for match in relevant)
    rejection_reasons = Counter(
        str(match.get("attribute_reason", ""))
        for match in relevant
        if str(match.get("attribute_pass", "")).lower() != "true"
    )
    reject_text = ""
    if rejection_reasons:
        reject_text = f" demotions={dict(rejection_reasons.most_common(3))}."
    evidence = (
        f"Track-level ReID: {first['top_child_name']}; votes={votes}/{len(crop_matches)}, "
        f"vote_ratio={vote_ratio:.2f}, mean_similarity={mean_sim:.3f}, p90_similarity={p90_sim:.3f}, "
        f"mean_margin={mean_margin:.3f}, median_margin={p50_margin:.3f}, "
        f"quality_pass={quality_pass_count}/{votes}, clothing_pass={attribute_pass_count}/{votes}, "
        f"stripe_match={stripe_match_count}/{votes}, mean_color_distance={color_distance_mean:.3f}, "
        f"top_gallery_regions={dict(crop_type_counts)}.{reject_text}"
    )
    return {
        "video": rows[0].get("video", "") if rows else video_name,
        "video_name": video_name,
        "person_cluster_id": cluster_id,
        "track_id": rows[0].get("track_id", "") if rows else "",
        "child_name": first["top_child_name"] if confidence == "high" else "",
        "class_name": first["top_class_name"] if confidence == "high" else "",
        "child_key": child_key if confidence == "high" else "",
        "candidate_child_name": first["top_child_name"],
        "candidate_class_name": first["top_class_name"],
        "candidate_child_key": child_key,
        "confidence": confidence,
        "score": round(float(score), 4),
        "margin": round(float(mean_margin), 4),
        "votes": votes,
        "vote_ratio": round(float(vote_ratio), 4),
        "crop_count": len(crop_matches),
        "quality_pass_count": quality_pass_count,
        "attribute_pass_count": attribute_pass_count,
        "attribute_pass_ratio": round(float(attribute_pass_ratio), 4),
        "stripe_match_ratio": round(float(stripe_match_ratio), 4),
        "color_distance_mean": round(float(color_distance_mean), 4),
        "conflict_count": 0,
        "time_start_sec": min((float(r.get("start_sec") or 0.0) for r in rows), default=0.0),
        "time_end_sec": max((float(r.get("end_sec") or 0.0) for r in rows), default=0.0),
        "mean_similarity": round(mean_sim, 4),
        "p90_similarity": round(p90_sim, 4),
        "median_margin": round(p50_margin, 4),
        "evidence": evidence,
        "method": "track_multi_crop_reid",
    }


def apply_conflict_demotion(rows: list[dict[str, Any]]) -> None:
    high_rows = [row for row in rows if row.get("confidence") == "high" and row.get("child_key")]
    for index, row in enumerate(high_rows):
        conflicts = 0
        for other in high_rows[index + 1 :]:
            if row["video_name"] != other["video_name"] or row["child_key"] != other["child_key"]:
                continue
            overlap = max(float(row["time_start_sec"]), float(other["time_start_sec"])) < min(
                float(row["time_end_sec"]), float(other["time_end_sec"])
            )
            if not overlap:
                continue
            conflicts += 1
            other["conflict_count"] = int(other.get("conflict_count") or 0) + 1
            if float(row["score"]) >= float(other["score"]):
                loser = other
            else:
                loser = row
            loser["confidence"] = "medium"
            loser["child_name"] = ""
            loser["class_name"] = ""
            loser["child_key"] = ""
            loser["evidence"] = f"{loser['evidence']} Demoted because another overlapping cluster matched the same child."
        row["conflict_count"] = int(row.get("conflict_count") or 0) + conflicts


def run_identity(moments: list[dict[str, str]], gallery: dict[str, Any], args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    extractor = MultiFeatureExtractor(device=args.device, deep_backend=args.deep_backend)
    grouped = group_moments(moments)
    rows: list[dict[str, Any]] = []
    crop_rows: list[dict[str, Any]] = []
    gallery_features = gallery["features"]
    debug_dir = args.output / "track_crops"
    video_shape_cache: dict[str, tuple[float, int, int]] = {}
    reader_cache: dict[str, AccurateFrameReader] = {}

    try:
        for group_index, ((video_name, cluster_id), group_rows) in enumerate(grouped.items(), start=1):
            video_path = Path(group_rows[0].get("video", ""))
            video_key = str(video_path)
            if video_key not in video_shape_cache:
                video_shape_cache[video_key] = video_info(video_path)
            if video_key not in reader_cache:
                reader = AccurateFrameReader(video_path)
                reader.__enter__()
                reader_cache[video_key] = reader
            reader = reader_cache[video_key]
            _, width, height = video_shape_cache[video_key]
            samples = select_track_samples(group_rows, args.max_crops_per_track)
            crops: list[np.ndarray] = []
            metas: list[dict[str, Any]] = []
            crop_attrs: list[dict[str, float]] = []
            adult_reasons: list[str] = []
            quality_reasons: list[str] = []
            offsets = temporal_offsets(args.temporal_offsets)
            for sample in samples:
                bbox = parse_list(sample.get("target_bbox", ""))
                if bbox is None:
                    continue
                reason = adult_filter_reason(bbox, width, height, args.max_height_ratio, args.max_area_ratio)
                if reason:
                    adult_reasons.append(reason)
                    continue
                t = float(sample.get("target_time_sec") or ((float(sample.get("start_sec") or 0.0) + float(sample.get("end_sec") or 0.0)) / 2.0))
                for offset in offsets:
                    sample_t = max(0.0, t + offset)
                    if abs(offset) < 1e-6:
                        frame = frame_from_thumbnail(sample)
                    else:
                        frame, actual_time, quality = reader.read_valid_near(sample_t)
                        sample_t = actual_time
                        if quality is None or not quality.decode_valid:
                            quality_reasons.append("frame_decode_invalid")
                            continue
                    if frame is None:
                        continue
                    if not frame_quality(frame).decode_valid:
                        quality_reasons.append("frame_decode_invalid")
                        continue
                    crop = crop_bbox(frame, tuple(bbox), pad_ratio=0.08)
                    if crop is None or crop.shape[0] < 18 or crop.shape[1] < 18:
                        continue
                    quality = crop_quality(crop)
                    attrs = {**clothing_attributes(crop), **quality}
                    if float(quality["quality_score"]) < args.min_raw_crop_quality:
                        quality_reasons.append(f"raw_quality={quality['quality_score']:.2f}")
                        continue
                    crops.append(crop)
                    crop_attrs.append(attrs)
                    metas.append({"time_sec": sample_t, "bbox": bbox, "moment_id": f"{sample.get('anonymous_child_id')}-{sample.get('start_sec')}"})
                    if len(crops) >= args.max_crops_per_track:
                        break
                if len(crops) >= args.max_crops_per_track:
                    break
            crop_matches: list[dict[str, Any]] = []
            if crops:
                features = extractor.encode(crops, batch_size=args.embed_batch).features
                sim_matrix = cosine_matrix(features, gallery_features)
                for crop_index, similarities in enumerate(sim_matrix):
                    ranked = child_scores_for_crop(similarities, gallery)
                    top = ranked[0]
                    second = ranked[1] if len(ranked) > 1 else {"similarity": 0.0, "child_key": ""}
                    margin = float(top["similarity"]) - float(second["similarity"])
                    attr_check = clothing_attribute_check(crop_attrs[crop_index], gallery_attrs(gallery, int(top["gallery_index"])), args)
                    if crop_index < args.max_debug_crops_per_track:
                        safe = f"{video_path.stem}_{cluster_id}_{crop_index:02d}_{top['child_name']}.jpg"
                        crop_path = debug_dir / safe
                        imwrite_unicode(crop_path, crops[crop_index])
                    else:
                        crop_path = Path("")
                    match = {
                        "video_name": video_name,
                        "person_cluster_id": cluster_id,
                        "crop_index": crop_index,
                        "time_sec": round(float(metas[crop_index]["time_sec"]), 3),
                        "bbox": [round(float(v), 2) for v in metas[crop_index]["bbox"]],
                        "top_child_key": top["child_key"],
                        "top_gallery_index": top["gallery_index"],
                        "top_child_name": top["child_name"],
                        "top_class_name": top["class_name"],
                        "top_crop_type": top["crop_type"],
                        "top_similarity": round(float(top["similarity"]), 4),
                        "second_child_key": second.get("child_key", ""),
                        "second_similarity": round(float(second.get("similarity", 0.0)), 4),
                        "margin": round(float(margin), 4),
                        **attr_check,
                        "debug_crop": str(crop_path) if crop_path else "",
                    }
                    crop_matches.append(match)
                    crop_rows.append(match)

            summary = summarize_track(video_name, cluster_id, group_rows, crop_matches, args)
            if (
                summary.get("confidence") == "high"
                and extractor.deep_backend == "none"
                and not args.allow_body_only_high
            ):
                summary["confidence"] = "medium"
                summary["child_name"] = ""
                summary["class_name"] = ""
                summary["child_key"] = ""
                summary["evidence"] = (
                    f"{summary.get('evidence', '')} Demoted: body-only local features are not reliable enough "
                    "for confirmed identity in distant surveillance footage."
                )
            if adult_reasons and not crop_matches:
                summary["evidence"] = f"Filtered as likely adult/near-camera target: {Counter(adult_reasons).most_common(2)}."
                summary["method"] = "adult_filter"
            elif quality_reasons and not crop_matches:
                summary["evidence"] = f"No identity binding: surveillance crops were too small/blurred/blank for parent-facing naming. {Counter(quality_reasons).most_common(3)}."
                summary["method"] = "crop_quality_filter"
            summary["feature_backend"] = extractor.deep_backend
            rows.append(summary)
            if group_index % 25 == 0:
                print(f"processed track groups {group_index}/{len(grouped)}")
    finally:
        for reader in reader_cache.values():
            reader.__exit__(None, None, None)

    apply_conflict_demotion(rows)
    return rows, crop_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Assign roster identities to anonymous child tracks using same-day clothing/body gallery.")
    parser.add_argument("--moments", required=True, type=Path)
    parser.add_argument("--gallery", required=True, type=Path)
    parser.add_argument("--output", default=Path("outputs/track_identity"), type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--deep-backend", default="open_clip", choices=["open_clip", "dinov2", "auto", "none"])
    parser.add_argument("--embed-batch", default=256, type=int)
    parser.add_argument("--max-crops-per-track", default=20, type=int)
    parser.add_argument("--temporal-offsets", default="-1.0,-0.5,0,0.5,1.0")
    parser.add_argument("--gallery-crop-types", default="upper_body,torso,full_visible_body,clothing_only")
    parser.add_argument("--max-debug-crops-per-track", default=2, type=int)
    parser.add_argument("--max-height-ratio", default=0.34, type=float)
    parser.add_argument("--max-area-ratio", default=0.038, type=float)
    parser.add_argument("--min-raw-crop-quality", default=0.12, type=float)
    parser.add_argument("--min-crop-quality", default=0.22, type=float)
    parser.add_argument("--min-quality-pass-crops", default=3, type=int)
    parser.add_argument("--min-attribute-pass-crops", default=3, type=int)
    parser.add_argument("--min-attribute-pass-ratio", default=0.60, type=float)
    parser.add_argument("--max-color-distance", default=0.78, type=float)
    parser.add_argument("--stripe-gallery-threshold", default=0.46, type=float)
    parser.add_argument("--min-stripe-crop-score", default=0.25, type=float)
    parser.add_argument("--min-stripe-match-ratio", default=0.70, type=float)
    parser.add_argument("--min-votes", default=5, type=int)
    parser.add_argument("--min-vote-ratio", default=0.60, type=float)
    parser.add_argument("--min-mean-similarity", default=0.50, type=float)
    parser.add_argument("--min-p90-similarity", default=0.56, type=float)
    parser.add_argument("--min-mean-margin", default=0.035, type=float)
    parser.add_argument("--min-median-margin", default=0.025, type=float)
    parser.add_argument("--allow-body-only-high", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    moments = read_csv(args.moments)
    allowed = {item.strip() for item in args.gallery_crop_types.split(",") if item.strip()}
    gallery = load_gallery(args.gallery, allowed_crop_types=allowed or None)
    rows, crop_rows = run_identity(moments, gallery, args)
    fields = [
        "video",
        "video_name",
        "person_cluster_id",
        "track_id",
        "child_name",
        "class_name",
        "child_key",
        "candidate_child_name",
        "candidate_class_name",
        "candidate_child_key",
        "confidence",
        "score",
        "margin",
        "votes",
        "vote_ratio",
        "crop_count",
        "quality_pass_count",
        "attribute_pass_count",
        "attribute_pass_ratio",
        "stripe_match_ratio",
        "color_distance_mean",
        "conflict_count",
        "time_start_sec",
        "time_end_sec",
        "mean_similarity",
        "p90_similarity",
        "median_margin",
        "evidence",
        "method",
        "feature_backend",
    ]
    write_csv(args.output / "track_identity.csv", rows, fields)
    write_csv(
        args.output / "crop_matches.csv",
        crop_rows,
        [
            "video_name",
            "person_cluster_id",
            "crop_index",
            "time_sec",
            "bbox",
            "top_child_key",
            "top_gallery_index",
            "top_child_name",
            "top_class_name",
            "top_crop_type",
            "top_similarity",
            "second_child_key",
            "second_similarity",
            "margin",
            "attribute_pass",
            "color_distance",
            "crop_quality",
            "crop_stripe_score",
            "gallery_stripe_score",
            "attribute_reason",
            "debug_crop",
        ],
    )
    high = sum(1 for row in rows if row.get("confidence") == "high")
    summary = {
        "moments": len(moments),
        "track_groups": len(rows),
        "high_confidence_tracks": high,
        "crop_matches": len(crop_rows),
        "gallery_items": int(gallery["features"].shape[0]),
        "feature_dim": int(gallery["features"].shape[1]),
        "elapsed_sec": round(time.perf_counter() - started, 3),
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

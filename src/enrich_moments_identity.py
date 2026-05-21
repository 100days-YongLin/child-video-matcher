from __future__ import annotations

import argparse
import ast
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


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
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def bbox_center_distance_ratio(a: list[float], b: list[float]) -> float:
    acx, acy = (a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0
    bcx, bcy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    diag = math.hypot(a[2] - a[0], a[3] - a[1])
    return math.hypot(acx - bcx, acy - bcy) / max(1.0, diag)


def target_match_quality(target_bbox: list[float], match_bbox: list[float]) -> float:
    iou = bbox_iou(target_bbox, match_bbox)
    distance_ratio = bbox_center_distance_ratio(target_bbox, match_bbox)
    if iou >= 0.2:
        return iou
    if distance_ratio <= 0.35:
        return max(0.05, 0.2 - distance_ratio * 0.35)
    return 0.0


def level_weight(level: str) -> float:
    if level == "high":
        return 3.0
    if level == "medium":
        return 1.0
    return 0.12


def empty_identity(message: str) -> dict[str, Any]:
    return {
        "identity_candidate": "",
        "identity_class": "",
        "identity_debug_candidate": "",
        "identity_debug_class": "",
        "identity_debug_child_key": "",
        "identity_confidence": "",
        "identity_score": "",
        "identity_evidence": message,
        "identity_method": "target_box_body_reid",
    }


def summarize_identity(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return empty_identity("No target-box identity candidate found; keep anonymous.")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row.get("best_child", "")].append(row)

    summaries = []
    for child, items in grouped.items():
        if not child:
            continue
        similarities = [float(item.get("best_similarity") or 0.0) for item in items]
        margins = [float(item.get("best_margin") or 0.0) for item in items]
        target_qualities = [float(item.get("_target_quality") or 0.0) for item in items]
        weighted_hits = sum(
            level_weight(item.get("confidence_level", "")) * float(item.get("_target_quality") or 0.0)
            for item in items
        )
        medium_hits = sum(1 for item in items if item.get("confidence_level") == "medium")
        high_hits = sum(1 for item in items if item.get("confidence_level") == "high")
        best = max(items, key=lambda item: (float(item.get("best_similarity") or 0.0), float(item.get("_target_quality") or 0.0)))
        score = weighted_hits + max(target_qualities) + (sum(similarities) / max(1, len(similarities))) + (sum(margins) * 2.0)
        summaries.append(
            {
                "child": child,
                "class_name": best.get("best_class", ""),
                "score": score,
                "medium_hits": medium_hits,
                "high_hits": high_hits,
                "mean_similarity": sum(similarities) / max(1, len(similarities)),
                "best_similarity": float(best.get("best_similarity") or 0.0),
                "best_margin": float(best.get("best_margin") or 0.0),
                "best_target_quality": float(best.get("_target_quality") or 0.0),
            }
        )

    if not summaries:
        return empty_identity("Only weak target-box identity candidates found; keep anonymous.")

    summaries.sort(key=lambda item: (item["score"], item["high_hits"], item["medium_hits"], item["best_similarity"]), reverse=True)
    best = summaries[0]
    confidence = "low"
    if (
        best["high_hits"] >= 2
        and best["best_similarity"] >= 0.70
        and best["best_margin"] >= 0.05
        and best["best_target_quality"] >= 0.30
    ):
        confidence = "high"
    elif (
        (best["high_hits"] >= 1 and best["medium_hits"] >= 1) or best["medium_hits"] >= 3
    ) and best["best_similarity"] >= 0.68 and best["best_margin"] >= 0.045 and best["best_target_quality"] >= 0.25:
        confidence = "medium"

    if confidence == "low":
        candidate = ""
        class_name = ""
    else:
        candidate = best["child"]
        class_name = best["class_name"]

    return {
        "identity_candidate": candidate,
        "identity_class": class_name,
        "identity_confidence": confidence,
        "identity_score": round(float(best["score"]), 4),
        "identity_evidence": (
            f"Target-box body ReID: {best['child']}; "
            f"high={best['high_hits']}, medium={best['medium_hits']}, "
            f"best_similarity={best['best_similarity']:.3f}, "
            f"margin={best['best_margin']:.3f}, "
            f"box_match={best['best_target_quality']:.3f}."
        ),
        "identity_method": "target_box_body_reid",
    }


def enrich_moments_from_tracks(moments: list[dict[str, str]], track_identity: list[dict[str, str]]) -> list[dict[str, Any]]:
    by_track: dict[tuple[str, str], dict[str, str]] = {}
    for row in track_identity:
        by_track[(basename(row.get("video", "") or row.get("video_name", "")), row.get("person_cluster_id", ""))] = row
        if row.get("video_name"):
            by_track[(row.get("video_name", ""), row.get("person_cluster_id", ""))] = row

    enriched: list[dict[str, Any]] = []
    for moment in moments:
        key = (basename(moment.get("video", "")), moment.get("person_cluster_id", ""))
        identity = by_track.get(key)
        updated = dict(moment)
        if not identity:
            updated.update(
                {
                    "identity_candidate": "",
                    "identity_class": "",
                    "identity_debug_candidate": "",
                    "identity_debug_class": "",
                    "identity_debug_child_key": "",
                    "identity_confidence": "low",
                    "identity_score": "",
                    "identity_evidence": "No track-level identity result; keep anonymous for parent-facing use.",
                    "identity_method": "track_multi_crop_reid",
                }
            )
        elif identity.get("confidence") == "high" and identity.get("child_name"):
            updated.update(
                {
                    "identity_candidate": identity.get("child_name", ""),
                    "identity_class": identity.get("class_name", ""),
                    "identity_debug_candidate": identity.get("child_name", ""),
                    "identity_debug_class": identity.get("class_name", ""),
                    "identity_debug_child_key": identity.get("child_key", ""),
                    "identity_confidence": "high",
                    "identity_score": identity.get("score", ""),
                    "identity_evidence": identity.get("evidence", ""),
                    "identity_method": identity.get("method", "track_multi_crop_reid"),
                }
            )
        else:
            candidate = identity.get("candidate_child_name", "")
            candidate_class = identity.get("candidate_class_name", "")
            updated.update(
                {
                    "identity_candidate": "",
                    "identity_class": "",
                    "identity_debug_candidate": candidate,
                    "identity_debug_class": candidate_class,
                    "identity_debug_child_key": identity.get("candidate_child_key", ""),
                    "identity_confidence": identity.get("confidence", "low") or "low",
                    "identity_score": identity.get("score", ""),
                    "identity_evidence": (
                        f"Anonymous for parent-facing use. Candidate={candidate}; "
                        f"{identity.get('evidence', '')}"
                    ).strip(),
                    "identity_method": identity.get("method", "track_multi_crop_reid"),
                }
            )
        enriched.append(updated)
    return enriched


def enrich_moments(moments: list[dict[str, str]], visual_matches: list[dict[str, str]]) -> list[dict[str, Any]]:
    matches_by_video: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in visual_matches:
        matches_by_video[basename(row.get("video", ""))].append(row)
    for rows in matches_by_video.values():
        rows.sort(key=lambda row: float(row.get("time_sec") or 0.0))

    enriched: list[dict[str, Any]] = []
    for moment in moments:
        video_key = basename(moment.get("video", ""))
        start = float(moment.get("start_sec") or 0.0)
        end = float(moment.get("end_sec") or 0.0)
        target_time = float(moment.get("target_time_sec") or ((start + end) / 2.0))
        target_bbox = parse_bbox(moment.get("target_bbox", ""))
        candidates: list[dict[str, Any]] = []
        if target_bbox is not None:
            for row in matches_by_video.get(video_key, []):
                if abs(float(row.get("time_sec") or 0.0) - target_time) > 1.25:
                    continue
                match_bbox = parse_bbox(row.get("bbox", ""))
                if match_bbox is None:
                    continue
                quality = target_match_quality(target_bbox, match_bbox)
                if quality <= 0:
                    continue
                candidate = dict(row)
                candidate["_target_quality"] = quality
                if candidate.get("confidence_level") in {"high", "medium"} or float(candidate.get("best_margin") or 0.0) >= 0.04:
                    candidates.append(candidate)

        updated = dict(moment)
        updated.update(summarize_identity(candidates))
        enriched.append(updated)
    return enriched


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Attach roster-name candidates to moment rows.")
    parser.add_argument("--moments", required=True, type=Path)
    parser.add_argument("--visual-matches", type=Path)
    parser.add_argument("--track-identity", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    moments = read_csv(args.moments)
    if args.track_identity:
        track_identity = read_csv(args.track_identity)
        enriched = enrich_moments_from_tracks(moments, track_identity)
    elif args.visual_matches:
        visual_matches = read_csv(args.visual_matches)
        enriched = enrich_moments(moments, visual_matches)
    else:
        raise SystemExit("Provide either --track-identity or --visual-matches")
    fields = list(moments[0].keys()) if moments else []
    for field in [
        "identity_candidate",
        "identity_class",
        "identity_debug_candidate",
        "identity_debug_class",
        "identity_debug_child_key",
        "identity_confidence",
        "identity_score",
        "identity_evidence",
        "identity_method",
    ]:
        if field not in fields:
            fields.append(field)
    write_csv(args.output, enriched, fields)
    linked = sum(1 for row in enriched if row.get("identity_candidate"))
    print(f"moments={len(enriched)} linked={linked} output={args.output}")


if __name__ == "__main__":
    main()

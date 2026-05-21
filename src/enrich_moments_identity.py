from __future__ import annotations

import argparse
import csv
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


def level_weight(level: str) -> float:
    if level == "high":
        return 3.0
    if level == "medium":
        return 1.0
    return 0.12


def summarize_identity(rows: list[dict[str, str]]) -> dict[str, Any]:
    if not rows:
        return {
            "identity_candidate": "",
            "identity_class": "",
            "identity_confidence": "",
            "identity_score": "",
            "identity_evidence": "未在该片段时间窗内找到可用身份候选",
            "identity_method": "time_window_body_reid",
        }

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row.get("best_child", "")].append(row)

    summaries = []
    for child, items in grouped.items():
        if not child:
            continue
        similarities = [float(item.get("best_similarity") or 0.0) for item in items]
        margins = [float(item.get("best_margin") or 0.0) for item in items]
        weighted_hits = sum(level_weight(item.get("confidence_level", "")) for item in items)
        medium_hits = sum(1 for item in items if item.get("confidence_level") == "medium")
        high_hits = sum(1 for item in items if item.get("confidence_level") == "high")
        score = weighted_hits + (sum(similarities) / max(1, len(similarities))) + (sum(margins) * 2.0)
        best = max(items, key=lambda item: float(item.get("best_similarity") or 0.0))
        summaries.append(
            {
                "child": child,
                "class_name": best.get("best_class", ""),
                "score": score,
                "hits": len(items),
                "medium_hits": medium_hits,
                "high_hits": high_hits,
                "mean_similarity": sum(similarities) / max(1, len(similarities)),
                "best_similarity": float(best.get("best_similarity") or 0.0),
                "best_margin": float(best.get("best_margin") or 0.0),
            }
        )

    if not summaries:
        return {
            "identity_candidate": "",
            "identity_class": "",
            "identity_confidence": "",
            "identity_score": "",
            "identity_evidence": "该片段只有低质量身份候选，保留匿名",
            "identity_method": "time_window_body_reid",
        }

    summaries.sort(key=lambda item: (item["score"], item["high_hits"], item["medium_hits"], item["best_similarity"]), reverse=True)
    best = summaries[0]
    confidence = "low"
    if best["high_hits"] >= 1 or (best["medium_hits"] >= 3 and best["best_similarity"] >= 0.64):
        confidence = "high"
    elif best["medium_hits"] >= 1 or best["best_similarity"] >= 0.66:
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
            f"时间窗衣服/身体ReID：{best['child']}，"
            f"高置信{best['high_hits']}次，中置信{best['medium_hits']}次，"
            f"最佳相似度{best['best_similarity']:.3f}，margin {best['best_margin']:.3f}"
        ),
        "identity_method": "time_window_body_reid",
    }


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
        candidates = [
            row
            for row in matches_by_video.get(video_key, [])
            if start <= float(row.get("time_sec") or 0.0) <= end and row.get("confidence_level") in {"high", "medium"}
        ]
        if not candidates:
            candidates = [
                row
                for row in matches_by_video.get(video_key, [])
                if start <= float(row.get("time_sec") or 0.0) <= end
            ]
        updated = dict(moment)
        updated.update(summarize_identity(candidates))
        enriched.append(updated)
    return enriched


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Attach roster-name candidates to moment rows from visual ReID matches.")
    parser.add_argument("--moments", required=True, type=Path)
    parser.add_argument("--visual-matches", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    moments = read_csv(args.moments)
    visual_matches = read_csv(args.visual_matches)
    enriched = enrich_moments(moments, visual_matches)
    fields = list(moments[0].keys()) if moments else []
    for field in [
        "identity_candidate",
        "identity_class",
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

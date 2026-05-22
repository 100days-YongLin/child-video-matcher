from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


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


def video_name(row: dict[str, str]) -> str:
    return Path(row.get("video", "")).name


def product_score(row: dict[str, str]) -> float:
    score = float(row.get("score") or 0.0)
    behavior = row.get("social_behavior", "")
    if behavior == "主动接近同伴":
        score += 0.08
    elif behavior == "同伴追随/轮流":
        score += 0.04
    elif behavior == "近距离同伴互动":
        score += 0.02
    elif behavior == "小组共同活动":
        score -= 0.045
    elif behavior in {"同区群体游戏", "平行游戏"}:
        score -= 0.08
    return score


def curate(rows: list[dict[str, str]], min_score: float, per_video: int) -> list[dict[str, str]]:
    by_video: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if float(row.get("score") or 0.0) < min_score:
            continue
        by_video[video_name(row)].append(row)

    candidates: list[dict[str, str]] = []
    for _, video_rows in sorted(by_video.items()):
        behavior_counts: dict[str, int] = {}
        track_counts: dict[str, int] = {}
        kept = 0
        for row in sorted(video_rows, key=product_score, reverse=True):
            behavior = row.get("social_behavior", "")
            track = row.get("person_cluster_id", "")
            if track_counts.get(track, 0) >= 1:
                continue
            if behavior_counts.get(behavior, 0) >= 1 and behavior not in {"同伴追随/轮流", "主动接近同伴"}:
                continue
            candidates.append(row)
            behavior_counts[behavior] = behavior_counts.get(behavior, 0) + 1
            track_counts[track] = track_counts.get(track, 0) + 1
            kept += 1
            if kept >= per_video:
                break

    global_caps = {
        "小组共同活动": 5,
        "同伴追随/轮流": 7,
        "近距离同伴互动": 4,
        "主动接近同伴": 3,
    }
    selected: list[dict[str, str]] = []
    behavior_totals: dict[str, int] = {}
    video_totals: dict[str, int] = {}
    for row in sorted(candidates, key=product_score, reverse=True):
        behavior = row.get("social_behavior", "")
        video = video_name(row)
        if behavior_totals.get(behavior, 0) >= global_caps.get(behavior, 2):
            continue
        if video_totals.get(video, 0) >= per_video:
            continue
        updated = dict(row)
        updated["original_score"] = row.get("score", "")
        updated["score"] = round(product_score(row), 4)
        selected.append(updated)
        behavior_totals[behavior] = behavior_totals.get(behavior, 0) + 1
        video_totals[video] = video_totals.get(video, 0) + 1
    return sorted(selected, key=lambda item: (video_name(item), float(item.get("start_sec") or 0.0)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Post-filter analyzed moments into a smaller product review set.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--min-score", default=0.84, type=float)
    parser.add_argument("--per-video", default=2, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_csv(args.input)
    selected = curate(rows, args.min_score, args.per_video)
    fields = list(rows[0].keys()) if rows else []
    if "original_score" not in fields:
        fields.append("original_score")
    write_csv(args.output / "moments.csv", selected, fields)
    summary = {
        "source": str(args.input),
        "output": str(args.output),
        "input_moments": len(rows),
        "moments": len(selected),
        "min_score": args.min_score,
        "per_video": args.per_video,
        "videos": len({video_name(row) for row in selected}),
        "note": "Curated anonymous review set; no automatic child identity is asserted.",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

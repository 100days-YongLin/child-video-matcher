from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_labels(value: str) -> list[str]:
    try:
        parsed = json.loads(value or "[]")
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def child_nickname(name: str) -> str:
    return name[-2:] if len(name) >= 2 else name or "宝贝"


def rewrite(row: dict[str, str]) -> tuple[str, str, bool]:
    name = row.get("child_name") or "宝贝"
    nick = child_nickname(name)
    primary = row.get("behavior_primary") or ""
    labels = set(read_labels(row.get("behavior_labels") or "[]"))
    interaction = row.get("behavior_interaction_type") or ""
    try:
        score = float(row.get("highlight_score") or 0)
    except ValueError:
        score = 0.0

    if score < 0.55:
        return row.get("parent_title") or "", row.get("parent_caption") or primary, True

    if interaction == "进餐" or "进餐" in labels:
        return f"{nick}的点心时间", f"{nick}坐在小桌边吃点心，面前有餐盘和杯子，老师在旁边照看着。", False

    if "玩玩具" in labels and ("球" in primary or "红色球" in primary):
        return f"{nick}的小球时间", f"{nick}今天和小球玩了一会儿，拿起、抛一抛、再追过去，小小动作很认真。", False

    if "玩玩具" in labels:
        return f"{nick}在玩玩具", f"{nick}在玩具区自己试着摆弄小玩具，小手忙忙碌碌，玩得很投入。", False

    if "桌面活动" in labels:
        meal_tokens = ["餐", "饭", "吃", "喝", "点心", "餐盘", "碗", "杯", "食物"]
        source = "".join(
            row.get(key, "")
            for key in [
                "behavior_primary",
                "behavior_scene_summary",
                "behavior_evidence",
                "parent_caption",
            ]
        )
        if any(token in source for token in meal_tokens):
            return row.get("parent_title") or f"{nick}的点心时间", row.get("parent_caption") or primary, True
        return f"{nick}的小手时间", f"{nick}坐在小桌边，低头摆弄手里的小物件，安安静静地研究了一会儿。", False

    if interaction == "老师互动" or "老师互动" in labels:
        if any(token in primary for token in ["举", "手", "模仿"]):
            return f"{nick}举手啦", f"{nick}跟着老师一起玩互动小游戏，还把小手举起来回应，画面很可爱。", False
        return f"{nick}和老师一起", f"{nick}靠近老师参与活动，跟着老师的节奏看一看、动一动。", False

    if interaction == "同伴互动" or "同伴互动" in labels:
        return f"{nick}和小伙伴", f"{nick}和小伙伴坐在一起玩玩具，大家围在一块儿，各自忙着探索。", False

    if "集体活动" in labels:
        if any(token in primary for token in ["举", "手", "模仿"]):
            return f"{nick}跟着做动作", f"{nick}坐在小朋友中间，跟着老师的节奏一起做动作，小手也参与进来啦。", False
        return f"{nick}在认真听", f"{nick}坐在地垫上看着老师，安安静静地跟着大家一起参加活动。", False

    if "走动" in labels:
        return f"{nick}到处看看", f"{nick}在教室里慢慢走一走、看一看，像是在熟悉自己的小天地。", False

    return f"{nick}的小片刻", row.get("parent_caption") or primary, False


def main() -> int:
    parser = argparse.ArgumentParser(description="Rewrite Qwen behavior copy into shorter parent-facing captions.")
    parser.add_argument("--input", type=Path, default=Path("outputs/yantian_519_full_video_face_scan_clips/child_video_matches_behavior.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/yantian_519_full_video_face_scan_clips/child_video_matches_behavior_cute.csv"))
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)

    for extra in ["parent_title_original", "parent_caption_original", "parent_copy_needs_review"]:
        if extra not in fields:
            fields.append(extra)

    rewritten = 0
    held = 0
    for row in rows:
        if not row.get("parent_caption"):
            continue
        row["parent_title_original"] = row.get("parent_title", "")
        row["parent_caption_original"] = row.get("parent_caption", "")
        title, caption, needs_review = rewrite(row)
        row["parent_title"] = title
        row["parent_caption"] = caption
        row["parent_copy_needs_review"] = "true" if needs_review else "false"
        rewritten += 1
        held += int(needs_review)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"rewritten={rewritten} needs_review={held} output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

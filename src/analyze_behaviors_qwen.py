from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

from openai import OpenAI


DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen3.6-plus"

SYSTEM_PROMPT = """你是幼儿园家长端“今日小片刻”文案助手。你的任务是基于短视频片段，识别被绿色框标出的孩子正在发生的可分享瞬间。

要求：
1. 重点观察绿色框标出的孩子，不要把其他孩子的行为误归因给目标孩子。
1.5. 如果孩子坐在桌边，桌面可见餐盘、碗、杯子、食物，或老师在旁边陪同分发/照看，应优先判断是否为“进餐/点心”。不要把吃饭、喝水、点心时间写成“摆弄小物件”。
2. 只描述视频中能看到的事实，不要推测姓名、性格、健康、家庭情况或敏感结论。
3. 给家长看的文字要像手机里的日常小记录：短、可爱、口语、具体，适合 2-3 岁孩子。
4. 不要写成评语、鉴定、课堂表现或发展评价。
5. 禁止使用这些词或类似表达：规则意识、课堂常规、专注力、沉稳、情绪稳定性、小天使、乖宝宝、表现很棒、能力、发展、评价、优秀、得力小帮手。
6. 可以用这些自然表达：小手、看一看、玩一会儿、跟着老师、和小伙伴、慢慢走、坐在地垫上、忙着研究、一起动一动。
7. 如果片段不够精彩，请把 highlight_score 降低，并在 needs_review 标 true。只要 highlight_score 低于 0.55，needs_review 必须是 true。
8. `highlight_level` 只能是 `低`、`中`、`高` 之一，并且必须和分数对应。
9. 输出里不要写“目标孩子”“目标儿童”“目标幼儿”，要直接使用传入的孩子名字。
8. 必须输出一个 JSON 对象，不要输出 Markdown，不要输出额外解释。
"""

USER_PROMPT_TEMPLATE = """请分析这段幼儿园监控短视频。

目标孩子：{child_name}
识别置信度：{confidence}
人脸相似度：{similarity}
片段时间：{start_sec}-{end_sec} 秒

请输出以下 JSON 字段：
{{
  "target_child_visible": true,
  "activity_area": "桌面区/地垫区/门口/走廊/玩具区/未知",
  "behavior_labels": ["走动"],
  "primary_behavior": "一句话描述目标孩子正在做什么",
  "interaction_type": "同伴互动/老师互动/独自活动/集体活动/进餐/等待/无法判断",
  "peer_interaction": false,
  "teacher_interaction": false,
  "scene_summary": "客观描述整个片段，50字以内",
  "parent_title": "适合家长看到的可爱短标题，6到10个字",
  "parent_caption": "适合推送给家长的日常小记录，35到55字，只写一两句话",
  "highlight_score": 0.0,
  "highlight_level": "低/中/高",
  "confidence": "高/中/低",
  "evidence": "判断依据，40字以内",
  "needs_review": false
}}

行为标签只能从这些词中选择，可多选：
走动、奔跑、等待、观察、进餐、阅读、玩玩具、桌面活动、同伴互动、老师互动、集体活动、独自活动、情绪表达、摔倒风险、无法判断。

进餐判定提示：
- 明确看到餐盘/碗/杯子/食物、孩子坐在餐桌位、老师陪同照看或分发餐点，即使手部细节不够清楚，也应标注“进餐”，interaction_type 写“进餐”，并在 evidence 里说明“餐具/餐盘/杯子/老师陪餐”等依据。
- 如果只能看到普通桌面和玩具/教具，才使用“桌面活动”。
- 不确定时写“无法判断”或降低 confidence，不要编造成玩具、小物件、研究东西。

parent_caption 风格示例：
- “可铭坐在小桌边，低头摆弄手里的小物件，安安静静地研究了一会儿。”
- “伊晞跟着老师一起做动作，小手也举起来啦，参与得很自然。”
- “婉旖和小球玩了一会儿，拿起、抛一抛，再追过去，小小动作很认真。”

不要写成这样：
- “展现了良好的规则意识和专注力。”
- “表现很棒，是老师得力的小帮手。”
- “体现了优秀的课堂常规。”

highlight_score 是 0 到 1 的数字：越适合作为家长可看的精彩瞬间分数越高。
- 普通走动、站立等待、独自坐着、无法判断：0.2 到 0.45，needs_review 必须 true。
- 安静桌面活动、普通观察、普通集体坐好：0.45 到 0.6，通常 needs_review 为 true，除非画面很有趣。
- 普通进餐/点心如果没有明显互动或表情高光：0.25 到 0.5，needs_review 必须 true；只能作为生活记录，不应包装成精彩瞬间。
- 清晰游戏、跟随老师动作、和小伙伴一起玩、明显开心互动：0.6 到 0.85，needs_review 可为 false。
- 只要 highlight_score < 0.55，needs_review 必须 true。

highlight_level 必须与 highlight_score 对齐：
- 低：highlight_score < 0.45
- 中：0.45 <= highlight_score < 0.65
- 高：highlight_score >= 0.65
"""

OUTPUT_COLUMNS = [
    "behavior_activity_area",
    "behavior_labels",
    "behavior_primary",
    "behavior_interaction_type",
    "behavior_peer_interaction",
    "behavior_teacher_interaction",
    "behavior_scene_summary",
    "parent_title",
    "parent_caption",
    "highlight_score",
    "highlight_level",
    "behavior_confidence",
    "behavior_evidence",
    "behavior_needs_review",
    "behavior_model",
    "behavior_error",
]


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def write_csv(path: Path, base_fields: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(base_fields)
    for column in OUTPUT_COLUMNS:
        if column not in fields:
            fields.append(column)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def public_url(path: str, asset_base: str) -> str:
    normalized = str(path or "").replace("\\", "/").lstrip("/")
    if normalized.startswith("http://") or normalized.startswith("https://"):
        return normalized
    if not asset_base:
        raise ValueError("clip is local; pass --asset-base with a public media URL prefix")
    from urllib.parse import quote

    return f"{asset_base.rstrip('/')}/{'/'.join(quote(part) for part in normalized.split('/'))}"


def parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise
        return json.loads(match.group(0))


def as_bool_text(value: Any) -> str:
    return "true" if bool(value) else "false"


def highlight_level_from_score(value: Any) -> str:
    try:
        score = float(value or 0)
    except (TypeError, ValueError):
        score = 0.0
    if score >= 0.65:
        return "高"
    if score >= 0.45:
        return "中"
    return "低"


def apply_result(row: dict[str, str], result: dict[str, Any], model: str, error: str = "") -> None:
    child_name = row.get("child_name") or row.get("identity_candidate") or ""

    def named(value: Any) -> str:
        text = str(value or "")
        if not child_name:
            return text
        return text.replace("目标孩子", child_name).replace("目标儿童", child_name).replace("目标幼儿", child_name)

    labels = result.get("behavior_labels") or []
    if isinstance(labels, str):
        labels = [labels]
    row["behavior_activity_area"] = str(result.get("activity_area") or "")
    row["behavior_labels"] = json.dumps(labels, ensure_ascii=False)
    row["behavior_primary"] = named(result.get("primary_behavior"))
    row["behavior_interaction_type"] = str(result.get("interaction_type") or "")
    row["behavior_peer_interaction"] = as_bool_text(result.get("peer_interaction"))
    row["behavior_teacher_interaction"] = as_bool_text(result.get("teacher_interaction"))
    row["behavior_scene_summary"] = named(result.get("scene_summary"))
    row["parent_title"] = named(result.get("parent_title"))
    row["parent_caption"] = named(result.get("parent_caption"))
    highlight_score = result.get("highlight_score")
    row["highlight_score"] = str(highlight_score or "")
    model_level = str(result.get("highlight_level") or "")
    row["highlight_level"] = model_level if model_level in {"低", "中", "高"} else highlight_level_from_score(highlight_score)
    row["behavior_confidence"] = str(result.get("confidence") or "")
    row["behavior_evidence"] = named(result.get("evidence"))
    row["behavior_needs_review"] = as_bool_text(result.get("needs_review"))
    row["behavior_model"] = model
    row["behavior_error"] = error


def analyze_row(client: OpenAI, row: dict[str, str], args: argparse.Namespace) -> dict[str, Any]:
    clip_path = row.get(args.clip_column) or row.get("annotated_clip") or row.get("clip", "")
    clip_url = public_url(clip_path, args.asset_base)
    prompt = USER_PROMPT_TEMPLATE.format(
        child_name=row.get("child_name") or row.get("identity_candidate") or "目标孩子",
        confidence=row.get("confidence") or row.get("identity_confidence") or "",
        similarity=row.get("face_similarity") or row.get("score") or "",
        start_sec=row.get("start_sec") or "",
        end_sec=row.get("end_sec") or "",
    )
    completion = client.chat.completions.create(
        model=args.model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": clip_url}, "fps": args.fps},
                    {"type": "text", "text": prompt},
                ],
            },
        ],
        temperature=args.temperature,
        extra_body={"enable_thinking": args.enable_thinking},
    )
    content = completion.choices[0].message.content or ""
    return parse_json_object(content)


def should_process(row: dict[str, str], args: argparse.Namespace) -> bool:
    if args.only_missing and row.get("parent_caption") and not row.get("behavior_error"):
        return False
    if args.confidence:
        allowed = {item.strip() for item in args.confidence.split(",") if item.strip()}
        if (row.get("confidence") or row.get("identity_confidence") or "") not in allowed:
            return False
    if args.min_score is not None:
        try:
            score = float(row.get("face_similarity") or row.get("score") or 0)
        except ValueError:
            score = 0.0
        if score < args.min_score:
            return False
    if args.min_duration is not None or args.max_duration is not None:
        try:
            duration = float(row.get("duration_sec") or 0)
        except ValueError:
            duration = 0.0
        if duration <= 0:
            try:
                duration = float(row.get("end_sec") or 0) - float(row.get("start_sec") or 0)
            except ValueError:
                duration = 0.0
        if args.min_duration is not None and duration < args.min_duration:
            return False
        if args.max_duration is not None and duration > args.max_duration:
            return False
    return True


def sort_key(row: dict[str, str]) -> tuple[float, float, float]:
    try:
        score = float(row.get("face_similarity") or row.get("score") or 0)
    except ValueError:
        score = 0.0
    try:
        margin = float(row.get("face_margin") or 0)
    except ValueError:
        margin = 0.0
    try:
        duration = float(row.get("duration_sec") or 0)
    except ValueError:
        duration = 0.0
    if duration <= 0:
        try:
            duration = float(row.get("end_sec") or 0) - float(row.get("start_sec") or 0)
        except ValueError:
            duration = 0.0
    duration_fit = -abs(duration - 12.0)
    return score, margin, duration_fit


def select_candidates(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, str]]:
    candidates = [row for row in rows if should_process(row, args)]
    candidates.sort(key=sort_key, reverse=True)
    if args.per_child is not None:
        selected: list[dict[str, str]] = []
        counts: dict[str, int] = {}
        for row in candidates:
            child = row.get("child_name") or row.get("identity_candidate") or ""
            if counts.get(child, 0) >= args.per_child:
                continue
            counts[child] = counts.get(child, 0) + 1
            selected.append(row)
        candidates = selected
    if args.random_sample:
        rng = random.Random(args.seed)
        rng.shuffle(candidates)
    if args.limit is not None:
        candidates = candidates[: args.limit]
    return candidates


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze child video clips with Qwen visual model.")
    parser.add_argument("--input", type=Path, default=Path("outputs/yantian_519_full_video_face_scan_clips/child_video_matches_confident_dedup.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/yantian_519_full_video_face_scan_clips/child_video_matches_behavior.csv"))
    parser.add_argument("--asset-base", default=os.getenv("PICTALE_ASSET_BASE", ""))
    parser.add_argument("--clip-column", default="annotated_clip", help="CSV column to use for model video input; falls back to clip.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    parser.add_argument("--confidence", default="high")
    parser.add_argument("--min-score", type=float, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--per-child", type=int, default=2, help="Max clips to analyze per child after sorting by confidence score.")
    parser.add_argument("--random-sample", action="store_true", help="Shuffle candidates before applying --limit.")
    parser.add_argument("--seed", type=int, default=20260526)
    parser.add_argument("--min-duration", type=float, default=8.0)
    parser.add_argument("--max-duration", type=float, default=16.0)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--only-missing", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Only print selected candidates; do not call the model.")
    args = parser.parse_args()

    fields, rows = read_csv(args.input)
    candidates = select_candidates(rows, args)

    print(f"input_rows={len(rows)} candidates={len(candidates)} model={args.model}")
    for index, row in enumerate(candidates[:20], start=1):
        print(
            "candidate",
            index,
            row.get("child_name") or row.get("identity_candidate") or "",
            row.get("confidence") or row.get("identity_confidence") or "",
            row.get("face_similarity") or row.get("score") or "",
            f"{(float(row.get('end_sec') or 0) - float(row.get('start_sec') or 0)):.1f}s",
            Path(str(row.get("clip", "")).replace("\\", "/")).name,
        )
    if args.dry_run:
        return 0

    api_key = os.getenv(args.api_key_env)
    if not api_key:
        print(f"Missing API key. Set {args.api_key_env}.", file=sys.stderr)
        return 2

    client = OpenAI(api_key=api_key, base_url=args.base_url)
    processed = 0
    for row in candidates:
        processed += 1
        child = row.get("child_name") or row.get("identity_candidate") or ""
        clip = Path(str(row.get("clip", "")).replace("\\", "/")).name
        try:
            result = analyze_row(client, row, args)
            apply_result(row, result, args.model)
            print(f"[{processed}/{len(candidates)}] ok {child} {clip} -> {row.get('parent_title')}")
        except Exception as exc:  # keep batch resumable
            apply_result(row, {}, args.model, error=str(exc))
            print(f"[{processed}/{len(candidates)}] error {child} {clip}: {exc}", file=sys.stderr)
        write_csv(args.output, fields, rows)
        if args.sleep:
            time.sleep(args.sleep)

    write_csv(args.output, fields, rows)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

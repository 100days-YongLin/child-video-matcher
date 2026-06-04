from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from frame_behavior_audit import build_images, call_model


AUDIT_COLUMNS = [
    "frame_audit_classification",
    "frame_audit_confidence",
    "frame_audit_evidence",
    "frame_audit_uncertainty",
    "frame_audit_caption_cn",
    "frame_audit_raw_json",
    "frame_audit_error",
]


RISK_WORDS = ["桌面活动", "玩玩具", "小物件", "摆弄", "独自活动"]


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    out_fields = list(fields)
    for column in AUDIT_COLUMNS:
        if column not in out_fields:
            out_fields.append(column)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=out_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def should_audit(row: dict[str, str]) -> bool:
    if not (row.get("video") and row.get("face_bbox") and row.get("clip")):
        return False
    if not (row.get("parent_title") or row.get("behavior_primary")):
        return False
    text = " ".join(
        row.get(key, "")
        for key in [
            "behavior_labels",
            "behavior_interaction_type",
            "behavior_primary",
            "parent_title",
            "parent_caption",
            "behavior_evidence",
        ]
    )
    return any(word in text for word in RISK_WORDS)


def safe_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def audit_times(row: dict[str, str]) -> list[float]:
    start = safe_float(row.get("start_sec", ""), 0.0)
    end = safe_float(row.get("end_sec", ""), start + 12.0)
    mid = safe_float(row.get("target_time_sec", ""), (start + end) / 2)
    return [round(max(start, mid - 4), 3), round(mid, 3), round(min(end, mid + 4), 3)]


def json_array(values: list[str]) -> str:
    return json.dumps(values, ensure_ascii=False)


def child_nick(row: dict[str, str]) -> str:
    name = row.get("child_name") or "孩子"
    return name[-2:] if len(name) >= 2 else name


def update_behavior_from_audit(row: dict[str, str], parsed: dict[str, Any]) -> None:
    classification = str(parsed.get("classification") or "")
    confidence = str(parsed.get("confidence") or "")
    evidence = parsed.get("evidence") or []
    if not isinstance(evidence, list):
        evidence = [str(evidence)]
    uncertainty = str(parsed.get("uncertainty") or "")
    caption = str(parsed.get("parent_safe_caption_cn") or "")
    nick = child_nick(row)

    row["frame_audit_classification"] = classification
    row["frame_audit_confidence"] = confidence
    row["frame_audit_evidence"] = json_array([str(item) for item in evidence])
    row["frame_audit_uncertainty"] = uncertainty
    row["frame_audit_caption_cn"] = caption
    row["frame_audit_raw_json"] = json.dumps(parsed, ensure_ascii=False)
    row["frame_audit_error"] = ""

    if classification == "MEAL_SNACK":
        row["behavior_labels"] = json_array(["进餐"])
        row["behavior_interaction_type"] = "进餐"
        row["behavior_primary"] = f"{nick}坐在餐桌旁吃点心，桌上能看到餐盘或食物，老师在旁边照看。"
        row["behavior_scene_summary"] = f"{nick}和小朋友坐在餐桌旁用餐，老师在旁边陪同照看。"
        row["parent_title"] = f"{nick}的点心时间"
        row["parent_caption"] = caption or f"{nick}坐在餐桌旁吃点心，老师在旁边照看着。"
        row["highlight_score"] = "0.35"
        row["highlight_level"] = "低"
        row["behavior_confidence"] = "高" if confidence == "high" else "中"
        row["behavior_evidence"] = "；".join(str(item) for item in evidence) or "餐桌、餐盘或食物和老师陪同构成进餐证据。"
        row["behavior_needs_review"] = "true"
        return

    if classification == "DRINKING":
        row["behavior_labels"] = json_array(["进餐"])
        row["behavior_interaction_type"] = "进餐"
        row["behavior_primary"] = f"{nick}坐在桌边喝水或点心时间休息，旁边有老师照看。"
        row["parent_title"] = f"{nick}喝水啦"
        row["parent_caption"] = caption or f"{nick}坐在桌边喝水，老师在旁边照看着。"
        row["highlight_score"] = "0.30"
        row["highlight_level"] = "低"
        row["behavior_confidence"] = "高" if confidence == "high" else "中"
        row["behavior_evidence"] = "；".join(str(item) for item in evidence)
        row["behavior_needs_review"] = "true"
        return

    if classification == "TOY_PLAY":
        old_interaction = row.get("behavior_interaction_type") or ""
        labels = ["玩玩具"]
        if old_interaction == "老师互动":
            labels.append("老师互动")
        elif old_interaction == "同伴互动":
            labels.append("同伴互动")
        row["behavior_labels"] = json_array(labels)
        row["behavior_interaction_type"] = old_interaction if old_interaction in {"老师互动", "同伴互动"} else "独自活动"
        row["behavior_primary"] = f"{nick}在地垫或玩具区摆弄玩具，周围没有进餐相关物品。"
        row["parent_title"] = f"{nick}在玩玩具"
        row["parent_caption"] = caption or f"{nick}在玩具区摆弄小玩具，安安静静地玩了一会儿。"
        row["highlight_score"] = row.get("highlight_score") or "0.35"
        row["highlight_level"] = row.get("highlight_level") or "低"
        row["behavior_confidence"] = "高" if confidence == "high" else "中"
        row["behavior_evidence"] = "；".join(str(item) for item in evidence)
        return

    if classification == "DESKTOP_ACTIVITY":
        row["behavior_labels"] = json_array(["桌面活动"])
        row["behavior_interaction_type"] = "独自活动"
        row["behavior_primary"] = f"{nick}坐在桌边进行普通桌面活动，未看到明确餐盘或食物证据。"
        row["parent_title"] = f"{nick}的桌边时间"
        row["parent_caption"] = caption or f"{nick}坐在桌边看着面前的东西，安静地待了一会儿。"
        row["highlight_score"] = "0.30"
        row["highlight_level"] = "低"
        row["behavior_confidence"] = "中"
        row["behavior_evidence"] = "；".join(str(item) for item in evidence)
        row["behavior_needs_review"] = "true"
        return

    if classification == "UNCLEAR":
        row["behavior_labels"] = json_array(["无法判断"])
        row["behavior_interaction_type"] = "无法判断"
        row["behavior_primary"] = f"{nick}所在区域画面细节不足，无法可靠判断具体活动。"
        row["parent_title"] = f"{nick}的小片刻"
        row["parent_caption"] = caption or f"{nick}在画面中短暂停留，但细节不够清楚，需要人工确认。"
        row["highlight_score"] = "0.20"
        row["highlight_level"] = "低"
        row["behavior_confidence"] = "低"
        row["behavior_evidence"] = uncertainty or "画面细节不足，模型无法可靠识别。"
        row["behavior_needs_review"] = "true"


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch re-audit risky behavior rows with multi-frame crops.")
    parser.add_argument("--input", type=Path, default=Path("outputs/yantian_519_full_video_face_scan_clips/child_video_matches_behavior.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/yantian_519_full_video_face_scan_clips/child_video_matches_behavior.csv"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--audit-dir", type=Path, default=Path("outputs/frame_behavior_audits"))
    parser.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    parser.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--model", default="qwen-vl-max-latest")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--only-missing", action="store_true")
    args = parser.parse_args()

    fields, rows = read_csv(args.input)
    candidates = [index for index, row in enumerate(rows) if should_audit(row)]
    if args.only_missing:
        candidates = [index for index in candidates if not rows[index].get("frame_audit_classification")]
    if args.limit is not None:
        candidates = candidates[: args.limit]
    print(f"input_rows={len(rows)} audit_candidates={len(candidates)}")

    for position, index in enumerate(candidates, start=1):
        row = rows[index]
        row_dir = args.audit_dir / f"row_{index:03d}_{row.get('child_name', 'child')}"
        call_args = SimpleNamespace(
            root=args.root,
            output_dir=row_dir,
            api_key_env=args.api_key_env,
            base_url=args.base_url,
            model=args.model,
            times=audit_times(row),
        )
        try:
            images, saved_paths = build_images(row, call_args)
            result = call_model(images, call_args)
            parsed = result.get("parsed") if isinstance(result.get("parsed"), dict) else {"raw": result.get("raw", "")}
            update_behavior_from_audit(row, parsed)
            (row_dir / "result.json").write_text(
                json.dumps(
                    {
                        "row_index": index,
                        "child_name": row.get("child_name", ""),
                        "video": row.get("video", ""),
                        "times": call_args.times,
                        "saved_images": saved_paths,
                        "audit": result,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(
                f"[{position}/{len(candidates)}] row={index} {row.get('child_name')} "
                f"{row.get('frame_audit_classification')} {row.get('frame_audit_confidence')}"
            )
        except Exception as exc:
            row["frame_audit_error"] = str(exc)
            print(f"[{position}/{len(candidates)}] row={index} ERROR {exc}")
        write_csv(args.output, fields, rows)

    write_csv(args.output, fields, rows)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

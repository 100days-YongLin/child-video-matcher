from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from frame_behavior_audit import build_images, call_model


EXCLUDED_CHILDREN = {"严婉旖"}

NICK_BY_NAME = {
    "何可铭": "可铭",
    "余思辰": "思辰",
    "宋凯": "凯凯",
    "罗以梣": "以梣",
    "黄裕辰": "裕辰",
    "曹宇薇": "宇薇",
}


def display_name(name: str) -> str:
    return NICK_BY_NAME.get(name, name[-2:] if len(name) >= 2 else name)


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def visible_default_rows(rows: list[dict[str, str]]) -> list[int]:
    indices: list[int] = []
    for index, row in enumerate(rows):
        if row.get("child_name") in EXCLUDED_CHILDREN:
            continue
        if row.get("confidence") != "high":
            continue
        if not (row.get("parent_caption") or row.get("behavior_primary")):
            continue
        indices.append(index)
    return indices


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


def parse_audit(result: dict[str, Any]) -> dict[str, Any]:
    parsed = result.get("parsed")
    if isinstance(parsed, dict):
        return parsed
    return {"raw": result.get("raw", "")}


def json_scalar(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description="Rerun frame audit for the default 49 visible Web rows.")
    parser.add_argument("--csv", type=Path, default=Path("outputs/yantian_519_full_video_face_scan_clips/child_video_matches_behavior.csv"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    parser.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--model", default="qwen-vl-max-latest")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--rows", default="", help="Comma-separated source CSV row indices to audit instead of default visible rows.")
    args = parser.parse_args()

    _, rows = read_csv(args.csv)
    if args.rows:
        indices = [int(item.strip()) for item in args.rows.split(",") if item.strip()]
    else:
        indices = visible_default_rows(rows)
    if args.limit is not None:
        indices = indices[: args.limit]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "audit_summary.csv"
    summary_fields = [
        "row_index",
        "child_name",
        "video_name",
        "start_sec",
        "end_sec",
        "old_title",
        "old_type",
        "classification",
        "confidence",
        "parent_title_cn",
        "parent_safe_caption_cn",
        "evidence",
        "evidence_cn",
        "highlight_score",
        "needs_review",
        "uncertainty",
        "error",
    ]
    summary_rows: list[dict[str, str]] = []

    print(f"visible_rows={len(indices)}")
    for position, index in enumerate(indices, start=1):
        row = rows[index]
        row_dir = args.output_dir / f"row_{index:03d}_{row.get('child_name', 'child')}"
        call_args = SimpleNamespace(
            root=args.root,
            output_dir=row_dir,
            api_key_env=args.api_key_env,
            base_url=args.base_url,
            model=args.model,
            times=audit_times(row),
            child_name=display_name(row.get("child_name", "")),
        )
        error = ""
        parsed: dict[str, Any] = {}
        result: dict[str, Any] = {}
        try:
            images, saved_paths = build_images(row, call_args)
            result = call_model(images, call_args)
            parsed = parse_audit(result)
            (row_dir / "result.json").write_text(
                json.dumps(
                    {
                        "row_index": index,
                        "child_name": row.get("child_name", ""),
                        "video": row.get("video", ""),
                        "start_sec": row.get("start_sec", ""),
                        "end_sec": row.get("end_sec", ""),
                        "target_time_sec": row.get("target_time_sec", ""),
                        "times": call_args.times,
                        "saved_images": saved_paths,
                        "audit": result,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception as exc:
            error = str(exc)
            row_dir.mkdir(parents=True, exist_ok=True)
            (row_dir / "error.txt").write_text(error, encoding="utf-8")

        evidence = parsed.get("evidence") or []
        if not isinstance(evidence, list):
            evidence = [str(evidence)]
        summary_rows.append(
            {
                "row_index": str(index),
                "child_name": row.get("child_name", ""),
                "video_name": row.get("video_name", ""),
                "start_sec": row.get("start_sec", ""),
                "end_sec": row.get("end_sec", ""),
                "old_title": row.get("parent_title", ""),
                "old_type": row.get("behavior_interaction_type", ""),
                "classification": str(parsed.get("classification") or ""),
                "confidence": str(parsed.get("confidence") or ""),
                "parent_title_cn": str(parsed.get("parent_title_cn") or ""),
                "parent_safe_caption_cn": str(parsed.get("parent_safe_caption_cn") or ""),
                "evidence": "；".join(str(item) for item in evidence),
                "evidence_cn": str(parsed.get("evidence_cn") or ""),
                "highlight_score": json_scalar(parsed.get("highlight_score")),
                "needs_review": json_scalar(parsed.get("needs_review")),
                "uncertainty": str(parsed.get("uncertainty") or ""),
                "error": error,
            }
        )
        with summary_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=summary_fields)
            writer.writeheader()
            writer.writerows(summary_rows)
        print(
            f"[{position}/{len(indices)}] row={index} {row.get('child_name')} "
            f"{summary_rows[-1]['classification']} {summary_rows[-1]['confidence']} {error}"
        )

    print(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

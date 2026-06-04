from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import datetime
from pathlib import Path


AUDIT_COLUMNS = [
    "frame_audit_classification",
    "frame_audit_confidence",
    "frame_audit_evidence",
    "frame_audit_uncertainty",
    "frame_audit_caption_cn",
    "frame_audit_run_dir",
]


NICK_BY_NAME = {
    "\u4f55\u53ef\u94ed": "\u53ef\u94ed",
    "\u4f59\u601d\u8fb0": "\u601d\u8fb0",
    "\u5b8b\u51ef": "\u51ef\u51ef",
    "\u7f57\u4ee5\u68e3": "\u4ee5\u68e3",
    "\u9ec4\u88d5\u8fb0": "\u88d5\u8fb0",
    "\u66f9\u5b87\u8587": "\u5b87\u8587",
}


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def nick_for(name: str) -> str:
    return NICK_BY_NAME.get(name, name[-2:] if len(name) >= 2 else name or "\u5b69\u5b50")


def child_named_caption(caption: str, child_name: str) -> str:
    nick = nick_for(child_name)
    text = caption.strip()
    if not text:
        return ""
    for placeholder in [
        "\u76ee\u6807\u5b69\u5b50",
        "\u76ee\u6807\u513f\u7ae5",
        "\u76ee\u6807\u5e7c\u513f",
        "\u8fd9\u4e2a\u5b69\u5b50",
        "\u5b69\u5b50",
    ]:
        text = text.replace(placeholder, nick)
    return text


CLASS_TO_INTERACTION = {
    "MEAL_SNACK": "\u8fdb\u9910",
    "DRINKING": "\u8fdb\u9910",
    "TOY_PLAY": "\u72ec\u81ea\u6d3b\u52a8",
    "DESKTOP_ACTIVITY": "\u72ec\u81ea\u6d3b\u52a8",
    "TEACHER_INTERACTION": "\u8001\u5e08\u4e92\u52a8",
    "PEER_INTERACTION": "\u540c\u4f34\u4e92\u52a8",
    "GROUP_ACTIVITY": "\u96c6\u4f53\u6d3b\u52a8",
    "WALKING_WAITING": "\u72ec\u81ea\u6d3b\u52a8",
    "UNCLEAR": "\u65e0\u6cd5\u5224\u65ad",
}

CLASS_TO_LABEL = {
    "MEAL_SNACK": "\u8fdb\u9910",
    "DRINKING": "\u559d\u6c34",
    "TOY_PLAY": "\u73a9\u73a9\u5177",
    "DESKTOP_ACTIVITY": "\u684c\u9762\u6d3b\u52a8",
    "TEACHER_INTERACTION": "\u8001\u5e08\u4e92\u52a8",
    "PEER_INTERACTION": "\u540c\u4f34\u4e92\u52a8",
    "GROUP_ACTIVITY": "\u96c6\u4f53\u6d3b\u52a8",
    "WALKING_WAITING": "\u8d70\u52a8",
    "UNCLEAR": "\u65e0\u6cd5\u5224\u65ad",
}

CLASS_TO_AREA = {
    "MEAL_SNACK": "\u9910\u684c\u533a",
    "DRINKING": "\u6c34\u6c60\u533a",
    "TOY_PLAY": "\u5730\u57ab/\u73a9\u5177\u533a",
    "DESKTOP_ACTIVITY": "\u684c\u9762\u533a",
    "TEACHER_INTERACTION": "\u6559\u5ba4\u6d3b\u52a8\u533a",
    "PEER_INTERACTION": "\u6559\u5ba4\u6d3b\u52a8\u533a",
    "GROUP_ACTIVITY": "\u5730\u57ab/\u96c6\u4f53\u6d3b\u52a8\u533a",
    "WALKING_WAITING": "\u6559\u5ba4\u6d3b\u52a8\u533a",
    "UNCLEAR": "\u672a\u77e5",
}


def highlight_level(score_text: str) -> str:
    try:
        score = float(score_text)
    except (TypeError, ValueError):
        score = 0.0
    if score >= 0.65:
        return "\u9ad8"
    if score >= 0.45:
        return "\u4e2d"
    return "\u4f4e"


def title_from_caption(classification: str, child_name: str, caption: str) -> str:
    nick = nick_for(child_name)
    if classification == "DRINKING":
        return f"{nick}\u559d\u6c34\u5566"
    if classification == "MEAL_SNACK":
        if "\u65e9\u9910" in caption or "\u5403\u65e9\u9910" in caption:
            return f"{nick}\u7684\u65e9\u9910\u65f6\u95f4"
        if "\u7528\u9910" in caption:
            return f"{nick}\u7684\u7528\u9910\u65f6\u95f4"
        return f"{nick}\u7684\u70b9\u5fc3\u65f6\u95f4"
    if classification == "TEACHER_INTERACTION":
        return f"{nick}\u548c\u8001\u5e08\u4e92\u52a8"
    if classification == "PEER_INTERACTION":
        return f"{nick}\u548c\u5c0f\u4f19\u4f34"
    if classification == "GROUP_ACTIVITY":
        return f"{nick}\u7684\u96c6\u4f53\u65f6\u5149"
    if classification == "TOY_PLAY":
        return f"{nick}\u73a9\u73a9\u5177"
    if classification == "WALKING_WAITING":
        return f"{nick}\u7684\u5c0f\u7247\u523b"
    if classification == "DESKTOP_ACTIVITY":
        return f"{nick}\u7684\u684c\u8fb9\u65f6\u95f4"
    if classification == "UNCLEAR":
        return f"{nick}\u7684\u5c0f\u7247\u523b"
    return ""


def model_title_or_fallback(audit: dict[str, str], classification: str, child_name: str, caption: str) -> str:
    title = child_named_caption(audit.get("parent_title_cn", ""), child_name)
    if title:
        return title
    return title_from_caption(classification, child_name, caption)


def evidence_cn_or_fallback(audit: dict[str, str], classification: str) -> str:
    evidence_cn = audit.get("evidence_cn", "").strip()
    if evidence_cn:
        for prefix in ["\u4f9d\u636e\u662f", "\u4f9d\u636e\uff1a", "\u4f9d\u636e:"]:
            if evidence_cn.startswith(prefix):
                evidence_cn = evidence_cn[len(prefix):].strip()
        return evidence_cn

    raw = audit.get("evidence", "").lower()
    points: list[str] = []
    if any(word in raw for word in ["dining table", "table"]):
        points.append("\u5728\u9910\u684c\u4f4d\u6216\u9910\u684c\u65c1")
    if any(word in raw for word in ["plate", "bowl", "cup", "food", "spoon", "drink"]):
        points.append("\u684c\u4e0a\u53ef\u89c1\u9910\u76d8\u3001\u676f\u5b50\u3001\u98df\u7269\u6216\u9910\u5177")
    if any(word in raw for word in ["teacher", "adult", "supervis"]):
        points.append("\u6709\u8001\u5e08\u6216\u6210\u4eba\u5728\u65c1\u8fb9\u7167\u770b")
    if any(word in raw for word in ["other children", "same table", "nearby"]):
        points.append("\u540c\u684c\u6216\u9644\u8fd1\u5c0f\u670b\u53cb\u4e5f\u5728\u540c\u4e00\u573a\u666f\u4e2d\u6d3b\u52a8")
    if any(word in raw for word in ["bib", "hand", "mouth", "eating", "holding food"]):
        points.append("\u59ff\u6001\u6216\u52a8\u4f5c\u7b26\u5408\u8fdb\u9910\u72b6\u6001")
    if any(word in raw for word in ["sink", "faucet", "water"]):
        points.append("\u4f4d\u4e8e\u6c34\u6c60\u6216\u6c34\u9f99\u5934\u65c1\uff0c\u6709\u996e\u6c34\u76f8\u5173\u52a8\u4f5c")

    if points:
        return "\u591a\u5e27\u590d\u6838\u4f9d\u636e\uff1a" + "\uff1b".join(dict.fromkeys(points)) + "\u3002"
    if classification == "DRINKING":
        return "\u591a\u5e27\u590d\u6838\u5224\u65ad\u4e3a\u559d\u6c34\u573a\u666f\uff0c\u5177\u4f53\u7ec6\u8282\u4ee5\u539f\u59cb\u5e27\u5ba1\u8ba1\u8bb0\u5f55\u4e3a\u51c6\u3002"
    return "\u591a\u5e27\u590d\u6838\u5224\u65ad\u4e3a\u70b9\u5fc3/\u8fdb\u9910\u573a\u666f\uff0c\u5177\u4f53\u7ec6\u8282\u4ee5\u539f\u59cb\u5e27\u5ba1\u8ba1\u8bb0\u5f55\u4e3a\u51c6\u3002"


def apply_audit(csv_path: Path, summary_path: Path, audit_dir: str, backup: bool) -> list[dict[str, str]]:
    fields, rows = read_csv(csv_path)
    for column in AUDIT_COLUMNS:
        if column not in fields:
            fields.append(column)

    _, audits = read_csv(summary_path)
    changed: list[dict[str, str]] = []
    if backup:
        backup_path = csv_path.with_name(
            f"{csv_path.stem}.before_apply_visible_audit_{datetime.now().strftime('%Y%m%d_%H%M%S')}{csv_path.suffix}"
        )
        shutil.copy2(csv_path, backup_path)
        print(f"backup={backup_path}")

    for audit in audits:
        classification = audit.get("classification", "")
        confidence = audit.get("confidence", "")
        if classification not in CLASS_TO_INTERACTION:
            continue
        index = int(audit["row_index"])
        row = rows[index]
        child_name = row.get("child_name", "")
        model_caption = child_named_caption(audit.get("parent_safe_caption_cn", ""), child_name)
        if not model_caption:
            continue

        old_title = row.get("parent_title", "")
        old_caption = row.get("parent_caption", "")
        old_type = row.get("behavior_interaction_type", "")

        row["frame_audit_classification"] = classification
        row["frame_audit_confidence"] = confidence
        row["frame_audit_evidence"] = audit.get("evidence", "")
        row["frame_audit_uncertainty"] = audit.get("uncertainty", "")
        row["frame_audit_caption_cn"] = audit.get("parent_safe_caption_cn", "")
        row["frame_audit_run_dir"] = audit_dir
        row["parent_caption"] = model_caption
        row["parent_title"] = model_title_or_fallback(audit, classification, child_name, model_caption)
        row["behavior_model"] = "qwen-vl-max-latest visible-frame-audit"
        row["behavior_error"] = ""
        row["behavior_confidence"] = "\u9ad8"
        row["behavior_needs_review"] = "true"
        if audit.get("needs_review", "").strip().lower() in {"true", "false"}:
            row["behavior_needs_review"] = audit["needs_review"].strip().lower()

        row["behavior_activity_area"] = CLASS_TO_AREA[classification]
        row["behavior_labels"] = json.dumps([CLASS_TO_LABEL[classification]], ensure_ascii=False)
        row["behavior_interaction_type"] = CLASS_TO_INTERACTION[classification]
        row["behavior_primary"] = model_caption
        row["behavior_scene_summary"] = model_caption
        row["behavior_evidence"] = evidence_cn_or_fallback(audit, classification)
        score = audit.get("highlight_score", "")
        if not score:
            score = "0.20" if classification == "UNCLEAR" else "0.35"
        row["highlight_score"] = score
        row["highlight_level"] = highlight_level(score)

        changed.append(
            {
                "row_index": str(index),
                "child_name": child_name,
                "classification": classification,
                "old_title": old_title,
                "new_title": row.get("parent_title", ""),
                "old_type": old_type,
                "new_type": row.get("behavior_interaction_type", ""),
                "old_caption": old_caption,
                "new_caption": model_caption,
            }
        )

    write_csv(csv_path, fields, rows)
    return changed


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply visible frame audit results using model captions, not fixed templates.")
    parser.add_argument("--csv", type=Path, default=Path("outputs/yantian_519_full_video_face_scan_clips/child_video_matches_behavior.csv"))
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--audit-dir", required=True)
    parser.add_argument("--no-backup", action="store_true")
    args = parser.parse_args()

    changed = apply_audit(args.csv, args.summary, args.audit_dir, not args.no_backup)
    print(f"changed={len(changed)}")
    for row in changed:
        print(
            f"{row['row_index']} {row['child_name']} {row['classification']} "
            f"{row['old_title']} -> {row['new_title']} | {row['new_caption']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

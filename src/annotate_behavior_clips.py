from __future__ import annotations

import argparse
import ast
import csv
from pathlib import Path

import cv2


OUTPUT_COLUMN = "annotated_clip"


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    out_fields = list(fields)
    if OUTPUT_COLUMN not in out_fields:
        out_fields.append(OUTPUT_COLUMN)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=out_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_bbox(value: str) -> list[float]:
    try:
        parsed = ast.literal_eval(value)
    except Exception:
        return []
    if not isinstance(parsed, (list, tuple)) or len(parsed) != 4:
        return []
    return [float(item) for item in parsed]


def duration(row: dict[str, str]) -> float:
    try:
        direct = float(row.get("duration_sec") or 0)
    except ValueError:
        direct = 0.0
    if direct > 0:
        return direct
    try:
        return float(row.get("end_sec") or 0) - float(row.get("start_sec") or 0)
    except ValueError:
        return 0.0


def sort_key(row: dict[str, str]) -> tuple[float, float, float]:
    try:
        score = float(row.get("face_similarity") or row.get("score") or 0)
    except ValueError:
        score = 0.0
    try:
        margin = float(row.get("face_margin") or 0)
    except ValueError:
        margin = 0.0
    return score, margin, -abs(duration(row) - 12.0)


def selected_rows(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, str]]:
    filtered = []
    allowed = {item.strip() for item in args.confidence.split(",") if item.strip()}
    for row in rows:
        if allowed and (row.get("confidence") or row.get("identity_confidence") or "") not in allowed:
            continue
        dur = duration(row)
        if dur < args.min_duration or dur > args.max_duration:
            continue
        if not parse_bbox(row.get("face_bbox") or ""):
            continue
        filtered.append(row)
    filtered.sort(key=sort_key, reverse=True)
    if args.per_child is not None:
        counts: dict[str, int] = {}
        selected = []
        for row in filtered:
            child = row.get("child_name") or row.get("identity_candidate") or ""
            if counts.get(child, 0) >= args.per_child:
                continue
            counts[child] = counts.get(child, 0) + 1
            selected.append(row)
        filtered = selected
    if args.limit is not None:
        filtered = filtered[: args.limit]
    return filtered


def expanded_target_box(face_bbox: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = face_bbox
    face_w = max(1.0, x2 - x1)
    face_h = max(1.0, y2 - y1)
    cx = (x1 + x2) / 2
    # Enlarge from face to upper-body region, enough for visual model target grounding.
    bx1 = cx - face_w * 2.2
    bx2 = cx + face_w * 2.2
    by1 = y1 - face_h * 1.2
    by2 = y2 + face_h * 6.0
    return (
        max(0, int(round(bx1))),
        max(0, int(round(by1))),
        min(width - 1, int(round(bx2))),
        min(height - 1, int(round(by2))),
    )


def enlarged_context_box(face_bbox: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = face_bbox
    face_w = max(1.0, x2 - x1)
    face_h = max(1.0, y2 - y1)
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    return (
        max(0, int(round(cx - face_w * 8.0))),
        max(0, int(round(cy - face_h * 4.0))),
        min(width - 1, int(round(cx + face_w * 10.0))),
        min(height - 1, int(round(cy + face_h * 11.0))),
    )


def add_target_zoom_inset(frame, face_bbox: list[float]) -> None:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = enlarged_context_box(face_bbox, width, height)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return

    inset_w = min(width // 3, 640)
    inset_h = int(round(inset_w * crop.shape[0] / max(1, crop.shape[1])))
    if inset_h > height // 2:
        inset_h = height // 2
        inset_w = int(round(inset_h * crop.shape[1] / max(1, crop.shape[0])))
    inset = cv2.resize(crop, (inset_w, inset_h), interpolation=cv2.INTER_CUBIC)
    pad = 24
    ox = width - inset_w - pad
    oy = height - inset_h - pad
    frame[oy : oy + inset_h, ox : ox + inset_w] = inset
    cv2.rectangle(frame, (ox, oy), (ox + inset_w, oy + inset_h), (40, 230, 80), 5)
    cv2.putText(
        frame,
        "TARGET ZOOM",
        (ox + 12, oy + 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def draw_marker(frame, face_bbox: list[float], child_name: str) -> None:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = expanded_target_box(face_bbox, width, height)
    green = (40, 230, 80)
    dark = (0, 45, 20)
    cv2.rectangle(frame, (x1, y1), (x2, y2), green, 6)
    cv2.rectangle(frame, (x1, y1), (x2, y2), dark, 2)

    fx1, fy1, fx2, fy2 = [int(round(v)) for v in face_bbox]
    cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), green, 3)
    label = "TARGET CHILD"
    label_y = max(34, y1 - 12)
    cv2.rectangle(frame, (x1, label_y - 30), (min(width - 1, x1 + 360), label_y + 8), dark, -1)
    cv2.putText(frame, label, (x1 + 10, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    add_target_zoom_inset(frame, face_bbox)


def annotate_clip(src: Path, dst: Path, face_bbox: list[float], child_name: str) -> None:
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open clip: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid clip dimensions: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create output clip: {dst}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            draw_marker(frame, face_bbox, child_name)
            writer.write(frame)
    finally:
        cap.release()
        writer.release()


def main() -> int:
    parser = argparse.ArgumentParser(description="Create target-marked clips for behavior analysis.")
    parser.add_argument("--input", type=Path, default=Path("outputs/yantian_519_full_video_face_scan_clips/child_video_matches_confident_dedup.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/yantian_519_full_video_face_scan_clips/child_video_matches_behavior_candidates.csv"))
    parser.add_argument("--media-root", type=Path, default=Path("."))
    parser.add_argument("--annotated-dir", default="outputs/yantian_519_full_video_face_scan_clips/behavior_annotated_clips")
    parser.add_argument("--confidence", default="high")
    parser.add_argument("--per-child", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-duration", type=float, default=8.0)
    parser.add_argument("--max-duration", type=float, default=16.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    fields, rows = read_csv(args.input)
    candidates = selected_rows(rows, args)
    print(f"input_rows={len(rows)} candidates={len(candidates)}")
    selected_ids = {id(row) for row in candidates}
    for index, row in enumerate(candidates, start=1):
        src_rel = str(row.get("clip") or "").replace("\\", "/")
        src = args.media_root / src_rel
        dst_rel = f"{args.annotated_dir.rstrip('/')}/{Path(src_rel).stem}_target.mp4"
        print(index, row.get("child_name"), row.get("face_similarity"), f"{duration(row):.1f}s", dst_rel)
        if args.dry_run:
            continue
        annotate_clip(src, args.media_root / dst_rel, parse_bbox(row.get("face_bbox") or ""), row.get("child_name") or "")
        row[OUTPUT_COLUMN] = dst_rel.replace("/", "\\")

    if not args.dry_run:
        for row in rows:
            if id(row) not in selected_ids:
                row.setdefault(OUTPUT_COLUMN, "")
        write_csv(args.output, fields, rows)
        print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

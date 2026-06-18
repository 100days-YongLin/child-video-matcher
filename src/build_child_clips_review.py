from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def basename(path: str) -> str:
    return Path(str(path or "")).name


def strip_extension(name: str) -> str:
    return Path(name).stem


def normalize_asset_path(path: str) -> str:
    value = str(path or "").replace("\\", "/").strip()
    if not value:
        return ""
    marker = "outputs/"
    if marker in value:
        return value[value.index(marker) :]
    return value.lstrip("/")


def to_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def child_identity(row: dict[str, str]) -> dict[str, str]:
    confirmed_name = row.get("identity_candidate", "").strip()
    confirmed_class = row.get("identity_class", "").strip()
    debug_name = row.get("identity_debug_candidate", "").strip()
    debug_class = row.get("identity_debug_class", "").strip()
    confidence = (row.get("identity_confidence", "") or "low").strip() or "low"
    anonymous = row.get("anonymous_child_id") or row.get("person_cluster_id") or "anonymous"

    if confirmed_name and confirmed_class and confidence == "high":
        return {
            "key": f"{confirmed_class}::{confirmed_name}",
            "name": confirmed_name,
            "className": confirmed_class,
            "status": "confirmed",
            "confidence": confidence,
        }
    if debug_name:
        return {
            "key": f"{debug_class or '待确认'}::{debug_name}",
            "name": debug_name,
            "className": debug_class or "待确认",
            "status": "pending",
            "confidence": confidence,
        }
    return {
        "key": f"anonymous::{anonymous}",
        "name": row.get("person_cluster_id", "").strip() or "匿名儿童",
        "className": "未绑定",
        "status": "anonymous",
        "confidence": confidence,
    }


def status_label(status: str, confidence: str) -> str:
    if status == "confirmed":
        return "已确认"
    if status == "pending":
        return f"待人工确认 / {confidence}"
    return "匿名待确认"


def build_payload(rows: list[dict[str, str]], source: Path) -> dict[str, Any]:
    moments: list[dict[str, Any]] = []
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for index, row in enumerate(rows):
        identity = child_identity(row)
        video_name = basename(row.get("video", "")) or row.get("video_name", "")
        start = to_float(row.get("start_sec", ""))
        end = to_float(row.get("end_sec", ""))
        clip = normalize_asset_path(row.get("clip", ""))
        thumb = normalize_asset_path(row.get("thumbnail", ""))
        moment = {
            "id": f"{strip_extension(video_name)}-{row.get('person_cluster_id') or row.get('track_id')}-{start:.3f}-{index}",
            "childKey": identity["key"],
            "childName": identity["name"],
            "childClass": identity["className"],
            "identityStatus": identity["status"],
            "identityStatusLabel": status_label(identity["status"], identity["confidence"]),
            "identityConfidence": identity["confidence"],
            "identityScore": to_float(row.get("identity_score", "")),
            "identityEvidence": row.get("identity_evidence", ""),
            "identityMethod": row.get("identity_method", ""),
            "video": row.get("video", ""),
            "videoName": video_name,
            "videoLabel": strip_extension(video_name),
            "personClusterId": row.get("person_cluster_id", ""),
            "trackId": row.get("track_id", ""),
            "anonymousChildId": row.get("anonymous_child_id", ""),
            "startSec": start,
            "endSec": end,
            "durationSec": to_float(row.get("duration_sec", ""), max(0.0, end - start)),
            "score": to_float(row.get("score", "")),
            "socialBehavior": row.get("social_behavior", "") or "未分类",
            "description": row.get("social_description") or row.get("description", ""),
            "primaryDimensionName": row.get("primary_dimension_name", ""),
            "thumbnail": thumb,
            "clip": clip,
            "hasClip": bool(clip),
            "reviewRequired": True,
            "notes": row.get("notes", ""),
        }
        moments.append(moment)
        grouped[identity["key"]].append(moment)

    children = []
    for key, child_moments in grouped.items():
        first = child_moments[0]
        children.append(
            {
                "key": key,
                "name": first["childName"],
                "className": first["childClass"],
                "status": first["identityStatus"],
                "statusLabel": first["identityStatusLabel"],
                "confidence": first["identityConfidence"],
                "momentCount": len(child_moments),
                "clipCount": sum(1 for item in child_moments if item["hasClip"]),
                "topScore": max((item["score"] for item in child_moments), default=0.0),
            }
        )
    children.sort(key=lambda item: (item["status"] != "confirmed", -item["topScore"], item["name"]))
    moments.sort(key=lambda item: (-item["score"], item["startSec"]))

    return {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "sourceCsv": str(source),
        "mode": "d09_child_clip_mvp",
        "summary": {
            "children": len(children),
            "moments": len(moments),
            "clips": sum(1 for item in moments if item["hasClip"]),
            "confirmedChildren": sum(1 for child in children if child["status"] == "confirmed"),
            "pendingChildren": sum(1 for child in children if child["status"] == "pending"),
            "anonymousChildren": sum(1 for child in children if child["status"] == "anonymous"),
        },
        "children": children,
        "moments": moments,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build child-centric JSON for the 12s clip review web page.")
    parser.add_argument("--input", required=True, type=Path, help="Enriched moments CSV.")
    parser.add_argument("--output", required=True, type=Path, help="Output child_clips.json path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_csv(args.input)
    payload = build_payload(rows, args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        "children={children} moments={moments} clips={clips} output={output}".format(
            output=args.output,
            **payload["summary"],
        )
    )


if __name__ == "__main__":
    main()

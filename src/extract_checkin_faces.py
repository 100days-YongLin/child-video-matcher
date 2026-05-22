from __future__ import annotations

import argparse
import json
import re
import shutil
import zipfile
from pathlib import Path


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
STATUS_MAP = {
    "有效入园": "入园",
    "有效离园": "离园",
}


def decode_zip_name(name: str) -> str:
    try:
        return name.encode("cp437").decode("utf-8")
    except UnicodeError:
        return name


def safe_filename(value: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value).strip(" .")


def parse_checkin_name(path_name: str) -> tuple[str, str] | None:
    stem = Path(path_name).stem
    parts = stem.split("-")
    if len(parts) < 2:
        return None
    child_name = parts[0].strip()
    status_raw = parts[1].strip()
    status = STATUS_MAP.get(status_raw)
    if not child_name or status is None:
        return None
    return child_name, status


def extract_faces(zip_path: Path, output_dir: Path, class_name: str) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            fixed_name = decode_zip_name(info.filename)
            if info.is_dir() or fixed_name.startswith("__MACOSX/"):
                continue
            suffix = Path(fixed_name).suffix.lower()
            if suffix not in VALID_EXTENSIONS:
                continue
            parsed = parse_checkin_name(fixed_name)
            if parsed is None:
                skipped.append({"source": fixed_name, "reason": "not_valid_checkin_or_checkout"})
                continue
            child_name, status = parsed
            output_name = f"{class_name}-{safe_filename(child_name)}-{status}{suffix}"
            output_path = output_dir / output_name
            with archive.open(info) as source, output_path.open("wb") as target:
                shutil.copyfileobj(source, target)
            rows.append(
                {
                    "source": fixed_name,
                    "output": str(output_path),
                    "class_name": class_name,
                    "child_name": child_name,
                    "status": status,
                }
            )
    summary = {
        "zip": str(zip_path),
        "output": str(output_dir),
        "photos": len(rows),
        "children": len({row["child_name"] for row in rows}),
        "status_counts": {status: sum(1 for row in rows if row["status"] == status) for status in sorted(STATUS_MAP.values())},
        "skipped": skipped,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract valid check-in/check-out photos from a Chinese-named zip.")
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--class-name", default="Yantian-519")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = extract_faces(args.zip, args.output, args.class_name)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

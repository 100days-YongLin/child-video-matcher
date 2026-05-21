from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from identity_features import (
    MultiFeatureExtractor,
    find_images,
    imread_unicode,
    imwrite_unicode,
    parse_child_name,
    registration_variants,
)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def build_gallery(face_dir: Path, output_dir: Path, extractor: MultiFeatureExtractor, batch_size: int) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    crop_dir = output_dir / "crops"
    images: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []

    for photo_path in find_images(face_dir):
        image = imread_unicode(photo_path)
        if image is None:
            continue
        class_name, child_name = parse_child_name(photo_path)
        child_key = f"{class_name}::{child_name}"
        variants = registration_variants(image)
        for index, (crop_type, crop) in enumerate(variants):
            crop_name = f"{class_name}-{child_name}-{crop_type}-{index}.jpg"
            crop_path = crop_dir / crop_name
            imwrite_unicode(crop_path, crop)
            images.append(crop)
            rows.append(
                {
                    "feature_index": len(rows),
                    "child_key": child_key,
                    "class_name": class_name,
                    "child_name": child_name,
                    "crop_type": crop_type,
                    "source_photo": str(photo_path),
                    "crop_path": str(crop_path),
                    "width": int(crop.shape[1]),
                    "height": int(crop.shape[0]),
                }
            )

    if not rows:
        raise SystemExit(f"No registration photos found under {face_dir}")

    features = extractor.encode(images, batch_size=batch_size).features
    np.savez_compressed(
        output_dir / "identity_gallery_features.npz",
        features=features,
        child_keys=np.array([row["child_key"] for row in rows], dtype=object),
        class_names=np.array([row["class_name"] for row in rows], dtype=object),
        child_names=np.array([row["child_name"] for row in rows], dtype=object),
        crop_types=np.array([row["crop_type"] for row in rows], dtype=object),
        crop_paths=np.array([row["crop_path"] for row in rows], dtype=object),
    )
    write_csv(
        output_dir / "identity_gallery.csv",
        rows,
        ["feature_index", "child_key", "class_name", "child_name", "crop_type", "source_photo", "crop_path", "width", "height"],
    )
    children = sorted({row["child_key"] for row in rows})
    return {
        "face_dir": str(face_dir),
        "output": str(output_dir),
        "children": len(children),
        "gallery_items": len(rows),
        "feature_dim": int(features.shape[1]),
        "feature_backend": extractor.deep_backend,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build same-day child clothing/body identity gallery from roster photos.")
    parser.add_argument("--face-dir", required=True, type=Path)
    parser.add_argument("--output", default=Path("outputs/identity_gallery"), type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--deep-backend", default="open_clip", choices=["open_clip", "dinov2", "auto", "none"])
    parser.add_argument("--batch-size", default=128, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    extractor = MultiFeatureExtractor(device=args.device, deep_backend=args.deep_backend)
    summary = build_gallery(args.face_dir, args.output, extractor, args.batch_size)
    summary["elapsed_sec"] = round(time.perf_counter() - started, 3)
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

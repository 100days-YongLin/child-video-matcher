from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class FeatureBatch:
    features: np.ndarray
    backend: str


def imread_unicode(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path: Path, image: np.ndarray) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        return False
    encoded.tofile(str(path))
    return True


def find_images(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in IMAGE_EXTENSIONS else []
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def parse_child_name(path: Path) -> tuple[str, str]:
    parts = path.stem.split("-")
    if len(parts) >= 3:
        return "-".join(parts[:2]), parts[-1]
    return "", path.stem


def crop_bbox(image: np.ndarray, bbox: tuple[float, float, float, float], pad_ratio: float = 0.0) -> np.ndarray | None:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    x1 -= bw * pad_ratio
    x2 += bw * pad_ratio
    y1 -= bh * pad_ratio
    y2 += bh * pad_ratio
    x1 = max(0, int(round(x1)))
    y1 = max(0, int(round(y1)))
    x2 = min(w, int(round(x2)))
    y2 = min(h, int(round(y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


def central_person_crop(image: np.ndarray) -> np.ndarray:
    """Fallback crop for registration photos when no detector is used."""
    h, w = image.shape[:2]
    x1 = int(w * 0.06)
    x2 = int(w * 0.94)
    y1 = int(h * 0.02)
    y2 = int(h * 0.98)
    return image[y1:y2, x1:x2]


def registration_variants(image: np.ndarray) -> list[tuple[str, np.ndarray]]:
    base = central_person_crop(image)
    h, w = base.shape[:2]
    specs = [
        ("full_visible_body", 0.00, 1.00, 0.00, 1.00),
        ("face", 0.00, 0.42, 0.18, 0.82),
        ("upper_body", 0.16, 0.72, 0.05, 0.95),
        ("torso", 0.30, 0.82, 0.06, 0.94),
        ("clothing_only", 0.42, 0.92, 0.08, 0.92),
    ]
    rows: list[tuple[str, np.ndarray]] = []
    for name, y1r, y2r, x1r, x2r in specs:
        y1 = max(0, min(h - 1, int(round(h * y1r))))
        y2 = max(y1 + 1, min(h, int(round(h * y2r))))
        x1 = max(0, min(w - 1, int(round(w * x1r))))
        x2 = max(x1 + 1, min(w, int(round(w * x2r))))
        crop = base[y1:y2, x1:x2]
        if crop.size:
            rows.append((name, crop))
    return rows


def _safe_resize(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    interpolation = cv2.INTER_AREA if image.shape[0] > size[1] or image.shape[1] > size[0] else cv2.INTER_LINEAR
    return cv2.resize(image, size, interpolation=interpolation)


def hsv_feature(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).astype(np.float32).flatten()
    denom = np.linalg.norm(hist)
    return hist / max(float(denom), 1e-6)


def lbp_feature(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(_safe_resize(image, (96, 96)), cv2.COLOR_BGR2GRAY)
    center = gray[1:-1, 1:-1]
    codes = np.zeros_like(center, dtype=np.uint8)
    neighbors = [
        gray[:-2, :-2],
        gray[:-2, 1:-1],
        gray[:-2, 2:],
        gray[1:-1, 2:],
        gray[2:, 2:],
        gray[2:, 1:-1],
        gray[2:, :-2],
        gray[1:-1, :-2],
    ]
    for bit, neighbor in enumerate(neighbors):
        codes |= ((neighbor >= center).astype(np.uint8) << bit)
    hist = cv2.calcHist([codes], [0], None, [32], [0, 256]).astype(np.float32).flatten()
    denom = np.linalg.norm(hist)
    return hist / max(float(denom), 1e-6)


def stripe_feature(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(_safe_resize(image, (128, 128)), cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    angle = np.mod(angle, 180.0)
    hist = np.zeros(18, dtype=np.float32)
    bins = np.minimum(17, (angle / 10.0).astype(np.int32))
    for idx in range(18):
        hist[idx] = float(mag[bins == idx].sum())
    row_profile = gray.mean(axis=1).astype(np.float32)
    col_profile = gray.mean(axis=0).astype(np.float32)
    row_fft = np.abs(np.fft.rfft(row_profile - row_profile.mean()))[:16].astype(np.float32)
    col_fft = np.abs(np.fft.rfft(col_profile - col_profile.mean()))[:16].astype(np.float32)
    feat = np.concatenate([hist, row_fft, col_fft])
    denom = np.linalg.norm(feat)
    return feat / max(float(denom), 1e-6)


def local_feature(image: np.ndarray) -> np.ndarray:
    return np.concatenate([hsv_feature(image), lbp_feature(image), stripe_feature(image)]).astype(np.float32)


class MultiFeatureExtractor:
    def __init__(self, device: str = "cuda:0", deep_backend: str = "open_clip") -> None:
        self.device = device
        self.deep_backend = "none"
        self.model: Any = None
        self.norm_params: tuple[Any, Any] | None = None
        if deep_backend in {"open_clip", "auto"}:
            self._try_open_clip()
        if self.model is None and deep_backend in {"dinov2", "auto"}:
            self._try_timm_dinov2()

    def _try_open_clip(self) -> None:
        try:
            import torch
            import open_clip

            device = self.device if torch.cuda.is_available() and self.device.startswith("cuda") else "cpu"
            model, _, _ = open_clip.create_model_and_transforms(
                "ViT-B-32",
                pretrained="laion2b_s34b_b79k",
                device=device,
            )
            model.eval()
            mean = torch.tensor((0.48145466, 0.4578275, 0.40821073), device=device).view(1, 3, 1, 1)
            std = torch.tensor((0.26862954, 0.26130258, 0.27577711), device=device).view(1, 3, 1, 1)
            self.device = device
            self.model = model
            self.norm_params = (mean, std)
            self.deep_backend = "open_clip_vit_b32"
        except Exception:
            self.model = None
            self.norm_params = None
            self.deep_backend = "none"

    def _try_timm_dinov2(self) -> None:
        try:
            import torch
            import timm

            device = self.device if torch.cuda.is_available() and self.device.startswith("cuda") else "cpu"
            model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0)
            model.to(device)
            model.eval()
            mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
            std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
            self.device = device
            self.model = model
            self.norm_params = (mean, std)
            self.deep_backend = "dinov2_vit_small_patch14"
        except Exception:
            self.model = None
            self.norm_params = None
            self.deep_backend = "none"

    def _preprocess_deep(self, images: list[np.ndarray]) -> Any:
        import torch

        resized = []
        for image in images:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            rgb = _safe_resize(rgb, (224, 224))
            resized.append(rgb)
        arr = np.stack(resized, axis=0)
        tensor = torch.from_numpy(arr).to(device=self.device, dtype=torch.float32).permute(0, 3, 1, 2).div_(255.0)
        assert self.norm_params is not None
        mean, std = self.norm_params
        return (tensor - mean) / std

    def _deep_features(self, images: list[np.ndarray], batch_size: int) -> np.ndarray:
        if self.model is None:
            return np.zeros((len(images), 0), dtype=np.float32)
        import torch

        feats: list[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(images), batch_size):
                batch = images[i : i + batch_size]
                tensor = self._preprocess_deep(batch)
                if self.deep_backend.startswith("open_clip"):
                    emb = self.model.encode_image(tensor)
                else:
                    emb = self.model(tensor)
                emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                feats.append(emb.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(feats, axis=0) if feats else np.zeros((0, 0), dtype=np.float32)

    def encode(self, images: list[np.ndarray], batch_size: int = 128) -> FeatureBatch:
        if not images:
            return FeatureBatch(np.zeros((0, 0), dtype=np.float32), self.deep_backend)
        local = np.stack([local_feature(image) for image in images], axis=0).astype(np.float32)
        deep = self._deep_features(images, batch_size)
        if deep.shape[1] > 0:
            # Keep handcrafted clothing cues influential instead of letting CLIP/DINO dominate.
            features = np.concatenate([deep * 0.70, local * 1.30], axis=1)
        else:
            features = local
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        features = features / np.maximum(norms, 1e-6)
        return FeatureBatch(features.astype(np.float32), self.deep_backend)


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)
    return a.astype(np.float32) @ b.astype(np.float32).T


def bbox_area_ratio(bbox: list[float], frame_width: int, frame_height: int) -> float:
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / max(1.0, float(frame_width * frame_height))


def bbox_height_ratio(bbox: list[float], frame_height: int) -> float:
    return max(0.0, bbox[3] - bbox[1]) / max(1.0, float(frame_height))


def bbox_center(bbox: list[float]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def center_distance(a: list[float], b: list[float]) -> float:
    ax, ay = bbox_center(a)
    bx, by = bbox_center(b)
    return math.dist((ax, ay), (bx, by))

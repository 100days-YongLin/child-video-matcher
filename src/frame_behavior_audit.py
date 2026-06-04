from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import imageio_ffmpeg
from openai import OpenAI
from PIL import Image, ImageDraw


DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-vl-max-latest"

PROMPT = """You are reviewing a kindergarten surveillance clip. The green rectangle marks the target child face.
The images show the same short moment: full frames and enlarged crops around the target child/table.

Task:
1. Classify the green-box target child's activity as exactly one of:
   MEAL_SNACK, DRINKING, TOY_PLAY, DESKTOP_ACTIVITY, TEACHER_INTERACTION, PEER_INTERACTION, GROUP_ACTIVITY, WALKING_WAITING, UNCLEAR.
2. Write parent-facing Chinese copy for this exact clip.
3. Write a separate Chinese evidence sentence that explains the visible basis. Do NOT repeat the caption as evidence.

Visual rules:
- Use visual evidence only. Do not infer personality, ability, learning outcomes, emotion, family context, or health.
- If the child is seated at a dining table and visible objects include plate/bowl/cup/food, or a teacher is supervising snack time, classify as MEAL_SNACK even if hand-to-mouth motion is not perfectly visible.
- If the child is near a sink/faucet/cup and appears to drink or handle water, classify as DRINKING.
- If the child is on a mat/floor with toys/blocks/cars and no meal items are visible, classify as TOY_PLAY.
- If the child is close to a teacher and visually oriented to the teacher, or the teacher is leaning in / pointing / holding or organizing toys directly beside the child, classify as TEACHER_INTERACTION even if toys are also present. In that case, mention toys as the interaction medium.
- If details are too small or ambiguous, use UNCLEAR and lower confidence.

Chinese copy rules:
- parent_title_cn: short, natural, 6-10 Chinese characters. Avoid generic repeated titles when visible details differ.
- Use the provided target child name or nickname in parent_title_cn and parent_safe_caption_cn. Do not write generic "孩子" if a name is provided.
- parent_safe_caption_cn: one short Chinese sentence for parents, based only on what is visible. Mention concrete details such as bib, cup, spoon, other children, teacher nearby, sink, toy car, blocks, sitting on mat, etc. when visible.
- evidence_cn: one Chinese sentence for internal review. It must start with visible evidence, e.g. "依据是..." or "多帧可见...". It must NOT be the same sentence as parent_safe_caption_cn.
- needs_review: true for ordinary meal/drink/waiting/unclear/static moments or confidence below high. Ordinary meal and drinking clips should be needs_review=true unless there is a strong interaction or expression.
- highlight_score: 0.20-0.45 for ordinary life records; 0.45-0.60 for normal play/group participation; above 0.60 only for clearly strong interaction or expressive moment.

Parent-copy style:
- The caption should feel like a concise daily daycare note, not a surveillance report and not a performance evaluation.
- Vary wording across similar clips by choosing the strongest visible detail: bib, cup, plate, spoon, food, teacher's hand, nearby classmates, sitting posture, hand-to-mouth motion, toy car, blocks, ball, mat, sink, doorway, walking direction.
- Do not use a fixed pattern such as "{name}坐在餐桌旁吃点心，老师在旁边照看".
- Do not overuse adjectives such as "认真", "乖乖", "可爱", "温馨". Use them only if the posture or scene supports them.
- Do not invent taste, emotion, speech, intention, or unseen actions. Avoid "吃得很香", "开心", "在聊天", "很喜欢", unless the visual evidence clearly supports it.
- If the clip is ordinary, make the caption plain but specific; do not make it sound like a highlight.
- evidence_cn should be more technical and concrete than the parent caption, naming the visible objects/actions that justify the classification.

Good caption examples:
- "可铭戴着小围兜坐在餐桌前，低头慢慢吃着点心。"
- "思辰和小朋友们围坐在餐桌边，面前放着餐盘和小杯子。"
- "逸宸坐在老师身边，拿着小玩具和老师一起看了看。"
- "凯凯在水池边停了一会儿，低头靠近水龙头喝水。"

Bad caption examples:
- "可铭坐在餐桌旁吃点心，老师在旁边照看着。"
- "孩子表现出了良好的专注力。"
- "宝宝吃得很开心很香。"

Return ONLY valid JSON, no markdown:
{
  "classification": "MEAL_SNACK|DRINKING|TOY_PLAY|DESKTOP_ACTIVITY|TEACHER_INTERACTION|PEER_INTERACTION|GROUP_ACTIVITY|WALKING_WAITING|UNCLEAR",
  "confidence": "high|medium|low",
  "parent_title_cn": "中文短标题",
  "parent_safe_caption_cn": "中文家长文案，一句话",
  "evidence_cn": "中文依据，一句话，不能重复正文",
  "highlight_score": 0.0,
  "needs_review": true,
  "evidence": ["short factual visual evidence in English or Chinese"],
  "contrast_reason": "why this is not the closest confusing class",
  "uncertainty": "what remains uncertain"
}
"""


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_bbox(value: str) -> list[float]:
    parsed = json.loads(value)
    if not isinstance(parsed, list) or len(parsed) != 4:
        raise ValueError(f"Invalid bbox: {value}")
    return [float(item) for item in parsed]


def extract_frame(ffmpeg: str, video: Path, time_sec: float, out_path: Path) -> Image.Image:
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(video),
            "-ss",
            str(time_sec),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(out_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return Image.open(out_path).convert("RGB")


def draw_full_frame(frame: Image.Image, bbox: list[float]) -> Image.Image:
    image = frame.copy()
    draw = ImageDraw.Draw(image)
    draw.rectangle(bbox, outline="lime", width=5)
    return image.resize((960, 540), Image.Resampling.LANCZOS)


def crop_target_context(frame: Image.Image, bbox: list[float], scale: int = 3) -> Image.Image:
    x1, y1, x2, y2 = bbox
    face_w = max(1.0, x2 - x1)
    face_h = max(1.0, y2 - y1)
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    crop_box = (
        max(0, int(cx - face_w * 13)),
        max(0, int(cy - face_h * 6)),
        min(frame.width, int(cx + face_w * 15)),
        min(frame.height, int(cy + face_h * 11)),
    )
    crop = frame.crop(crop_box)
    crop = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(crop)
    draw.rectangle(
        [
            (x1 - crop_box[0]) * scale,
            (y1 - crop_box[1]) * scale,
            (x2 - crop_box[0]) * scale,
            (y2 - crop_box[1]) * scale,
        ],
        outline="lime",
        width=8,
    )
    return crop


def data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def parse_model_json(content: str) -> dict[str, Any]:
    content = content.strip()
    if content.startswith("```"):
        content = content.strip("`")
        content = content.removeprefix("json").strip()
    return json.loads(content)


def build_images(row: dict[str, str], args: argparse.Namespace) -> tuple[list[dict[str, str]], list[str]]:
    video = args.root / row["video"]
    bbox = parse_bbox(row["face_bbox"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    images: list[dict[str, str]] = []
    saved_paths: list[str] = []
    for time_sec in args.times:
        frame = extract_frame(ffmpeg, video, time_sec, args.output_dir / f"frame_{time_sec:g}.jpg")
        for label, image in [
            (f"full frame at {time_sec:g}s", draw_full_frame(frame, bbox)),
            (f"enlarged target/table crop at {time_sec:g}s", crop_target_context(frame, bbox)),
        ]:
            out_path = args.output_dir / f"{label.replace(' ', '_').replace('/', '_')}.jpg"
            image.save(out_path, quality=94)
            saved_paths.append(str(out_path.resolve()))
            images.append({"label": label, "url": data_url(image)})
    return images, saved_paths


def call_model(images: list[dict[str, str]], args: argparse.Namespace) -> dict[str, Any]:
    api_key = os.getenv(args.api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key env var: {args.api_key_env}")
    child_name = getattr(args, "child_name", "") or ""
    child_hint = f"\nTarget child name for Chinese copy: {child_name}\n" if child_name else ""
    content: list[dict[str, Any]] = [{"type": "text", "text": PROMPT + child_hint}]
    for image in images:
        content.append({"type": "text", "text": image["label"]})
        content.append({"type": "image_url", "image_url": {"url": image["url"]}})

    client = OpenAI(api_key=api_key, base_url=args.base_url)
    response = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": content}],
        temperature=0,
    )
    raw = response.choices[0].message.content or ""
    try:
        parsed = parse_model_json(raw)
    except Exception:
        parsed = {"raw": raw}
    return {"model": args.model, "raw": raw, "parsed": parsed}


def main() -> int:
    parser = argparse.ArgumentParser(description="Re-audit one short behavior clip using multi-frame target crops.")
    parser.add_argument("--csv", type=Path, default=Path("outputs/yantian_519_full_video_face_scan_clips/child_video_matches_behavior.csv"))
    parser.add_argument("--row-index", type=int, required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/debug_frame_behavior_audit"))
    parser.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--times", type=float, nargs="+", default=[112, 116, 120])
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    rows = read_rows(args.csv)
    row = rows[args.row_index]
    args.child_name = row.get("child_name", "")
    images, saved_paths = build_images(row, args)
    result = {
        "row_index": args.row_index,
        "child_name": row.get("child_name", ""),
        "video": row.get("video", ""),
        "start_sec": row.get("start_sec", ""),
        "end_sec": row.get("end_sec", ""),
        "target_time_sec": row.get("target_time_sec", ""),
        "saved_images": saved_paths,
        "audit": call_model(images, args),
    }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

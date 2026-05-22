# child-video-matcher

Offline tools and a small review web UI for matching kindergarten children to surveillance video clips. The repository contains only source code and demo wiring. It intentionally does not include private videos, child photos, generated thumbnails, clips, CSV outputs, model weights, or OSS credentials.

## What This Does

- Scans dated classroom or entrance videos for face matches against same-day child check-in/check-out photos.
- Produces a CSV of candidate child-to-video matches with confidence, similarity, time range, thumbnail path, and clip path.
- Generates thumbnails and short MP4 clips for review.
- Serves a static Web UI that lets reviewers filter by child, confidence, video, score, and inspect the matching clip.
- Supports local assets under `/outputs/...` or remote assets on an object storage URL.

## Repository Layout

```text
src/
  scan_519_face_videos.py        # scan videos and generate face-match rows
  match_519_child_moments.py     # classify/deduplicate candidate matches
  extract_checkin_faces.py       # prepare entry/exit roster photos
  same_frame_identity_audit.py   # audit boxes in crowded frames
  video_quality.py               # video/frame quality helpers
web/
  index.html                     # static review UI
  app.js                         # CSV loading, filters, asset URL mapping
  styles.css                     # review UI styles
tests/
  test_*.py                      # focused unit tests for shared helpers
requirements.txt
```

## Data Required For The Demo

Put generated data beside the repo in an `outputs/` directory. The Web UI expects this shape:

```text
outputs/
  yantian_519_full_video_face_scan_clips/
    child_video_matches_confident_dedup.csv
    summary.json
    thumbnails/
      *.jpg
    clips_confident_dedup/
      *.mp4
  yantian_519_checkin_faces_all/
    Yantian-519-<child-name>-入园.jpg
    Yantian-519-<child-name>-离园.jpg
```

Required CSV columns for the current Web UI include:

```text
child_name, confidence, face_similarity, face_margin,
video, video_name, start_sec, end_sec, duration_sec,
thumbnail, clip
```

The `thumbnail` and `clip` fields should normally be paths like:

```text
outputs/yantian_519_full_video_face_scan_clips/thumbnails/example.jpg
outputs/yantian_519_full_video_face_scan_clips/clips_confident_dedup/example.mp4
```

## Run Locally

Install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run tests:

```powershell
python -m pytest tests
```

Serve the Web UI from the repository root:

```powershell
python -m http.server 8765
```

Open:

```text
http://localhost:8765/web/
```

For a fully local demo, set the asset base in `web/index.html` to an empty string:

```html
<script>
  window.PICTALE_ASSET_BASE = "";
</script>
```

Then the UI will load images and videos from local `/outputs/...` paths.

## Use OSS Or Another Object Store For Media

For deployment, keep `outputs/*.csv` and `summary.json` on the web server, but upload large images and videos to object storage. Set:

```html
<script>
  window.PICTALE_ASSET_BASE = "https://your-object-storage.example.com/your-bucket";
</script>
```

If the CSV contains:

```text
outputs/yantian_519_full_video_face_scan_clips/thumbnails/a.jpg
```

the browser will request:

```text
https://your-object-storage.example.com/your-bucket/outputs/yantian_519_full_video_face_scan_clips/thumbnails/a.jpg
```

Recommended cache headers:

```text
images: Cache-Control: public, max-age=2592000, immutable
videos: Cache-Control: no-store
html/js/css/csv: Cache-Control: no-cache
```

## Generate A 5.19 Face-Match Dataset

The exact paths depend on your private video and roster-photo folders. Example flow:

```powershell
python src\extract_checkin_faces.py `
  --input "path\to\checkin_photos" `
  --output outputs\yantian_519_checkin_faces_all

python src\scan_519_face_videos.py `
  --video-dir "path\to\videos" `
  --face-dir outputs\yantian_519_checkin_faces_all `
  --output outputs\yantian_519_full_video_face_scan_clips

python src\match_519_child_moments.py `
  --input outputs\yantian_519_full_video_face_scan_clips\child_video_matches.csv `
  --output outputs\yantian_519_full_video_face_scan_clips\child_video_matches_confident_dedup.csv
```

Do not commit `outputs/`, raw videos, child photos, generated clips, generated thumbnails, or model weights.

## Privacy Notes

This project handles sensitive child images and surveillance video. Keep raw inputs and generated media out of Git. Use private storage with appropriate access controls, retention policy, and reviewer permissions.

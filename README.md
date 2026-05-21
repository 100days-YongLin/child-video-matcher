# 托育监控视频精彩瞬间 MVP

本工程用于对托育监控视频做第一版离线试跑：

- 疑似儿童人形检测与视频内匿名轨迹归类
- 对碎片 Track 做二次合并，生成匿名儿童 `C001/C002`
- 候选“精彩瞬间”窗口评分
- 托育社会行为弱标签：小组共同活动、近距离同伴互动、同伴追随/轮流、主动接近同伴、平行游戏、独立探索等
- 输出缩略图、结构化 JSON/CSV、可选 8-15 秒原声短视频
- 使用当天注册照做全自动衣服/身体 ReID 身份绑定

默认身份策略按家长端保守阈值执行：只有轨迹级多帧投票达到 `high` 的片段才写入儿童姓名；其他候选保持匿名。

## 快速运行

```powershell
python src/analyze_moments.py --input "D:\260520监控视频\监控视频" --output "D:\260520监控视频\outputs" --limit-videos 1 --max-seconds 120 --make-clips
```

完整跑全部素材时去掉 `--limit-videos` 和 `--max-seconds`。

## 输出

- `outputs/summary.json`：完整结构化结果
- `outputs/moments.csv`：候选精彩瞬间列表
- `outputs/thumbnails/*.jpg`：候选窗口缩略图
- `outputs/clips/*.mp4`：候选窗口原声切片，依赖 `imageio-ffmpeg`

## Web 可视化

先确保已经生成 `outputs/moments.csv`、`outputs/thumbnails` 和 `outputs/clips`。如果存在 `outputs/moments_identity_propagated.csv`，前端会优先读取高置信身份绑定结果。

```powershell
python -m http.server 8765
```

浏览器打开：

```text
http://localhost:8765/web/
```

## 全自动身份绑定

当天注册照包含衣服时，先生成外观库，再做轨迹级投票，最后融合回精彩片段：

```powershell
python src\build_identity_gallery.py --face-dir "监控视频\幼儿人脸照片-05月21日" --output outputs\identity_gallery --deep-backend none
python src\track_reid_identity.py --moments outputs\moments_target_raw.csv --gallery outputs\identity_gallery --output outputs\track_identity --deep-backend none --temporal-offsets=-1,-0.5,0,0.5,1 --min-votes 3 --min-vote-ratio 0.55 --min-mean-similarity 0.70 --min-p90-similarity 0.76 --min-mean-margin 0.035 --min-median-margin 0.02
python src\enrich_moments_identity.py --moments outputs\moments_target_raw.csv --track-identity outputs\track_identity\track_identity.csv --output outputs\moments_identity_propagated.csv
```

GPU/OpenCLIP 评测版可用于看召回，但不建议直接作为家长端阈值：

```powershell
python src\build_identity_gallery.py --face-dir "监控视频\幼儿人脸照片-05月21日" --output outputs\identity_gallery_openclip --deep-backend open_clip --device cuda:0
python src\track_reid_identity.py --moments outputs\moments_target_raw.csv --gallery outputs\identity_gallery_openclip --output outputs\track_identity_openclip --deep-backend open_clip --device cuda:0
```

## 重要限制

- 现阶段使用通用 YOLO person 检测，不是托育儿童专用模型。
- “发展维度标签”是启发式弱标签，只能用于人工初筛，不应用作自动推送或评估结论。
- 音频暂未做笑声/儿语/教师赞扬识别，只在切片时保留原声。
- 注册照日期/衣服必须与监控日期一致；跨天或换衣服的视频会自动身份错配，应保持匿名或重新采集当天注册照。

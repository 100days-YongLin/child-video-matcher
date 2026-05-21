# 托育监控视频精彩瞬间 MVP

本工程用于对托育监控视频做第一版离线试跑：

- 疑似儿童人形检测与视频内匿名轨迹归类
- 对碎片 Track 做二次合并，生成匿名儿童 `C001/C002`
- 候选“精彩瞬间”窗口评分
- 托育社会行为弱标签：小组共同活动、近距离同伴互动、同伴追随/轮流、主动接近同伴、平行游戏、独立探索等
- 输出缩略图、结构化 JSON/CSV、可选 8-15 秒原声短视频

当前阶段没有儿童打卡照或花名册，输出只代表同一视频内的匿名儿童簇，不能视为真实儿童身份。脚本会按目标框高度/面积过滤明显成人，并对同一视频内碎片 Track 做保守合并，但仍需人工复核。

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

先确保已经生成 `outputs/moments.csv`、`outputs/thumbnails` 和 `outputs/clips`，再启动本地服务：

```powershell
python -m http.server 8765
```

浏览器打开：

```text
http://localhost:8765/web/
```

## 重要限制

- 现阶段使用通用 YOLO person 检测，不是托育儿童专用模型。
- “发展维度标签”是启发式弱标签，只能用于人工初筛，不应用作自动推送或评估结论。
- 音频暂未做笑声/儿语/教师赞扬识别，只在切片时保留原声。
- 没有打卡照时无法做真实身份绑定，只能做匿名轨迹。

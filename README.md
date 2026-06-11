# child-video-matcher

托育监控视频片段识别与家长端 Review Web。这个仓库只保存代码、测试和文档，不保存儿童视频、打卡照片、生成片段、缩略图、CSV 结果、模型权重或任何密钥。

## 项目目标

把长时间托育监控视频转成可审核、可展示的儿童在园小片段：

- 用同日入园/离园打卡照建立儿童参考图库。
- 扫描监控视频，生成儿童候选片段。
- 通过画面质量、身份置信、同帧多儿童审计过滤低质结果。
- 用视觉模型审计片段行为，生成标题、家长文案、依据和复核标记。
- 用静态 Web 页面查看儿童、视频、片段、置信度和行为观察。

## 算法技术方案文档

飞书主文档：[算法技术路线和方案](https://fcnupfi7uk2l.feishu.cn/docx/ZNNUdoTEKoXDhMxPWUMcDae2n1b)

该飞书文档是项目算法链路、产品目标、验证口径、待实现事项和流程图的主说明文档。后续只要项目算法链路、阈值口径、数据产物、报告逻辑、部署边界或安全策略发生变化，必须同步更新飞书文档，并在相关提交说明中注明。

## 当前数据口径

本地和服务器上的完整素材不进 Git。当前 5.19 盐田样本使用过：

- 11 个监控视频。
- 同日入园/离园打卡照片。
- 343 条儿童-视频原始候选。
- 默认 Web 展示经过人工轻量去重后的高置信、有文案片段。

这些数字是项目样本状态，不是代码仓库自带数据。

## 代码结构

```text
src/
  analyze_moments.py             # 原始精彩片段候选生成
  scan_519_face_videos.py        # 全视频人脸扫描，生成儿童-视频候选
  match_519_child_moments.py     # 候选去重、置信度筛选
  extract_checkin_faces.py       # 入园/离园打卡照人脸抽取
  build_identity_gallery.py      # 身份图库构建
  track_reid_identity.py         # 轨迹级身份绑定
  same_frame_identity_audit.py   # 同帧多儿童 ReID 审计
  video_quality.py               # 灰屏/饱和度/清晰度等质量指标
  frame_behavior_audit.py        # 多帧视觉行为审计 prompt 与调用
  rerun_visible_frame_audit.py   # 对 Web 可见片段重跑行为审计
  apply_visible_frame_audit.py   # 将视觉审计结果合并回 Web CSV
  analyze_behaviors_qwen.py      # 早期 Qwen 行为分析脚本
  annotate_behavior_clips.py     # 片段标注/目标框可视化
  rewrite_parent_copy.py         # 轻量家长端文案改写
web/
  index.html                     # Review Web 主页面
  algorithm.html                 # 算法流程说明页
  app.js                         # CSV 加载、筛选、详情展示
  styles.css                     # 页面样式
tests/
  test_same_frame_identity_audit.py
  test_video_quality.py
requirements.txt
DEPLOYMENT.md
```

## 不提交的数据

`.gitignore` 已明确排除：

- `监控视频/`
- `盐田托育园/`
- `outputs/`
- 所有常见视频文件。
- 打卡照 zip、生成包、模型权重。
- `.env`、密钥、证书文件。

如果重装系统前要保留素材，需要单独备份这些目录；GitHub 只保存代码。

## 本地安装

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -r requirements.txt
```

建议另外安装本机 `ffmpeg`，并保证命令行可以直接执行：

```powershell
ffmpeg -version
```

## 运行测试

```powershell
python -m pytest tests
```

## 启动 Web

Web 是静态页面，默认从仓库根目录下的 `outputs/...` 读取 CSV、缩略图和片段：

```powershell
python -m http.server 8765
```

打开：

```text
http://localhost:8765/web/
```

当前 Web 默认读取：

```text
outputs/yantian_519_full_video_face_scan_clips/child_video_matches_behavior.csv
outputs/yantian_519_full_video_face_scan_clips/summary.json
outputs/yantian_519_checkin_faces_all/
```

如果这些数据不存在，页面可以打开，但不会有片段结果。

## 典型处理流程

### 1. 提取打卡照人脸

```powershell
python src\extract_checkin_faces.py `
  --input "path\to\checkin_photos" `
  --output outputs\yantian_519_checkin_faces_all
```

### 2. 扫描视频生成候选

```powershell
python src\scan_519_face_videos.py `
  --video-dir "path\to\videos" `
  --face-dir outputs\yantian_519_checkin_faces_all `
  --output outputs\yantian_519_full_video_face_scan_clips
```

### 3. 候选去重和筛选

```powershell
python src\match_519_child_moments.py `
  --input outputs\yantian_519_full_video_face_scan_clips\child_video_matches.csv `
  --output outputs\yantian_519_full_video_face_scan_clips\child_video_matches_confident_dedup.csv
```

### 4. 行为视觉审计

设置 API Key 时只放环境变量，不写进代码或文档：

```powershell
$env:OPENAI_API_KEY = "..."
```

对 Web 可见片段重跑审计：

```powershell
python src\rerun_visible_frame_audit.py `
  --input outputs\yantian_519_full_video_face_scan_clips\child_video_matches_behavior.csv `
  --output-dir outputs\visible_frame_audit `
  --root .
```

合并审计结果：

```powershell
python src\apply_visible_frame_audit.py `
  --input outputs\yantian_519_full_video_face_scan_clips\child_video_matches_behavior.csv `
  --audit outputs\visible_frame_audit\audit_summary.csv `
  --output outputs\yantian_519_full_video_face_scan_clips\child_video_matches_behavior.csv
```

## 算法要点

- 先保证解码质量：避免 OpenCV 随机 seek 在 HEVC 监控视频上取到灰帧。
- 片段进入评分前要看 `decode_valid_ratio`、灰度标准差、饱和度、边缘密度。
- 身份绑定只作为候选，不把低票数、低 margin 的结果包装成确认姓名。
- 多儿童同帧时，审计目标框和“最像所选儿童”的框是否一致。
- 行为文案由视觉审计输出，正文写给家长，依据留给内部复核。
- 宁可少展示片段，也不要为了数量补低质片段。

## 隐私和安全

本项目处理儿童图像和托育监控视频，默认按敏感数据处理：

- 原始视频、打卡照片、生成片段和缩略图不要提交 Git。
- API Key、服务器密码、对象存储密钥只放本机环境变量或安全密钥管理工具。
- 对外演示前先确认授权、访问控制和数据留存策略。

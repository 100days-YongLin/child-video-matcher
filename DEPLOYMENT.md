# Deployment Notes

本文档记录部署方式和运维注意事项。不要在本文档或仓库中写入服务器密码、API Key、对象存储密钥或儿童素材。

## 当前线上服务

- Public URL: `http://1.13.249.102:8876/web/`
- SSH user: `ubuntu`
- Remote project directory: `/home/ubuntu/yantian519-web`
- Service command currently used on server: `python3 /home/ubuntu/yantian519-web/cache_server.py`
- Service port: `8876`

说明：服务器密码不进入 Git。重装系统前如果还需要当前远端数据，应从服务器或本机 `outputs/` 单独备份素材和生成结果。

## 仓库部署边界

GitHub 仓库只推：

- `src/` 算法代码。
- `web/` 静态页面。
- `tests/` 单元测试。
- `README.md`、`DEPLOYMENT.md`、`requirements.txt`。

GitHub 仓库不推：

- `outputs/`
- 原始监控视频。
- 打卡照片或压缩包。
- 生成缩略图、生成 clips、审计结果 CSV。
- 模型权重。
- 密码、API Key、服务器证书。

## 本地打包思路

如果需要重新部署 Web，服务器目录至少需要：

```text
/home/ubuntu/yantian519-web/
  web/
    index.html
    algorithm.html
    app.js
    styles.css
  outputs/
    yantian_519_full_video_face_scan_clips/
      child_video_matches_behavior.csv
      summary.json
      thumbnails/
      clips...
    yantian_519_checkin_faces_all/
```

代码仓库只能恢复 `web/` 和脚本；`outputs/` 需要从私有备份恢复。

## 远端更新步骤

1. 在本地确认 Web 可运行：

```powershell
python -m http.server 8765
```

2. 打开本地页面检查：

```text
http://localhost:8765/web/
```

3. 上传代码或静态页面到服务器。

4. 上传必要的私有 `outputs/` 数据到服务器。上传前先在服务器备份旧 CSV：

```bash
mkdir -p /home/ubuntu/yantian519-web/backups
cp /home/ubuntu/yantian519-web/outputs/yantian_519_full_video_face_scan_clips/child_video_matches_behavior.csv \
  /home/ubuntu/yantian519-web/backups/child_video_matches_behavior-$(date +%Y%m%d-%H%M%S).csv
```

5. 重新访问线上页面：

```text
http://1.13.249.102:8876/web/
```

## 2026-06-01 轻量文案整理

- 未重跑视觉模型。
- 只轻量修改 Web 展示 CSV 的家长端文案。
- 何可铭默认可见高置信片段从 26 条减少到 11 条，主要删除重复的餐桌吃点心和重复围坐片段。
- 保留了入园、进餐、喝水、老师互动、集体活动等不同类型。
- 远端上传前已备份旧 CSV。

## 重新部署后的验收

- Web 可打开。
- 默认结果数量符合当前产品口径。
- 儿童筛选可用。
- 缩略图、视频片段、入园/离园照片可加载。
- 家长文案和依据不重复。
- 没有灰屏缩略图。
- 低置信身份不会被当成确认姓名展示。

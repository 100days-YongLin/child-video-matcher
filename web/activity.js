const activityState = {
  profile: null,
  analysis: null,
  selectedIndex: 0,
};

const profilePath = "../outputs/yantian_20260601_activity_profile_sample2_tuned2/active_windows.json";
const analysisPath = "../outputs/yantian_20260601_moments_sample2_window/summary.json";
const readerFixAnalysisPath = "../outputs/yantian_20260601_moments_d09_readerfix_debug/summary.json";

const $ = (id) => document.getElementById(id);

function basename(path) {
  return String(path || "").split(/[\\/]/).filter(Boolean).pop() || "";
}

function stripExtension(name) {
  return name.replace(/\.[^.]+$/, "");
}

function minutes(seconds) {
  return `${(Number(seconds || 0) / 60).toFixed(1)}m`;
}

function percent(value) {
  return `${(Number(value || 0) * 100).toFixed(1)}%`;
}

function formatTime(seconds) {
  const total = Math.max(0, Math.round(Number(seconds || 0)));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function analysisByVideoName() {
  const results = [
    ...(activityState.analysis?.results || []),
    ...(activityState.readerFixAnalysis?.results || []),
  ];
  return new Map(results.map((item) => [basename(item.video), item]));
}

function thumbUrls(video) {
  const stem = stripExtension(video.video_name);
  const knownThumbs = {
    D08_20260601091727: ["00000003", "00000007"],
    D09_20260601082102: ["00000307", "00000507"],
  };
  return (knownThumbs[stem] || [])
    .map((name) => `../outputs/yantian_20260601_activity_profile_sample2_tuned2/thumbnails/${stem}/${name}.jpg`);
}

async function loadJson(path) {
  const response = await fetch(path, { cache: "no-store" });
  if (!response.ok) throw new Error(`${path} ${response.status}`);
  return response.json();
}

function renderMetrics() {
  const videos = activityState.profile?.videos || [];
  const totalDuration = videos.reduce((sum, video) => sum + Number(video.duration_sec || 0), 0);
  const totalActive = videos.reduce((sum, video) => sum + Number(video.active_sec || 0), 0);
  $("metricVideos").textContent = String(videos.length);
  $("metricDuration").textContent = minutes(totalDuration);
  $("metricActive").textContent = minutes(totalActive);
  $("metricRatio").textContent = percent(totalDuration ? totalActive / totalDuration : 0);
  $("videoCount").textContent = `${videos.length} 个视频`;
  const params = activityState.profile?.parameters || {};
  $("parameterText").textContent = [
    `motion=${params.motion_threshold}`,
    `changed=${params.changed_ratio_threshold}`,
    `buffer=${params.buffer_before}/${params.buffer_after}s`,
    `merge=${params.merge_gap}s`,
    params.use_ffprobe ? "ffprobe=on" : "ffprobe=off",
  ].join(" · ");
}

function renderVideoList() {
  const analysisMap = analysisByVideoName();
  const list = $("videoList");
  list.innerHTML = "";
  (activityState.profile?.videos || []).forEach((video, index) => {
    const analysis = analysisMap.get(video.video_name);
    const button = document.createElement("button");
    button.className = `activity-video-card${index === activityState.selectedIndex ? " is-active" : ""}`;
    button.type = "button";
    button.innerHTML = `
      <span>${video.video_name}</span>
      <strong>${percent(video.active_ratio)}</strong>
      <small>${minutes(video.active_sec)} / ${minutes(video.duration_sec)} · ${video.windows.length} 窗口 · ${analysis?.info?.processed_frames || 0} 帧</small>
    `;
    button.addEventListener("click", () => {
      activityState.selectedIndex = index;
      render();
    });
    list.appendChild(button);
  });
}

function renderTimeline(video) {
  const timeline = $("timeline");
  timeline.innerHTML = "";
  const duration = Number(video.duration_sec || 0);
  (video.windows || []).forEach((window, index) => {
    const start = Number(window.start || 0);
    const end = Number(window.end || 0);
    const segment = document.createElement("button");
    segment.type = "button";
    segment.className = "timeline-window";
    segment.style.left = `${Math.max(0, (start / duration) * 100)}%`;
    segment.style.width = `${Math.max(0.3, ((end - start) / duration) * 100)}%`;
    segment.title = `#${index + 1} ${formatTime(start)} - ${formatTime(end)}`;
    segment.textContent = String(index + 1);
    timeline.appendChild(segment);
  });
}

function renderWindows(video) {
  const rows = $("windowRows");
  rows.innerHTML = "";
  (video.windows || []).forEach((window, index) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${index + 1}</td>
      <td>${formatTime(window.start)}</td>
      <td>${formatTime(window.end)}</td>
      <td>${minutes(window.duration_sec)}</td>
    `;
    rows.appendChild(tr);
  });
  $("windowCount").textContent = `${video.windows?.length || 0} 个窗口`;
}

function renderThumbs(video) {
  const grid = $("thumbGrid");
  grid.innerHTML = "";
  thumbUrls(video).forEach((url) => {
    const figure = document.createElement("figure");
    const img = document.createElement("img");
    img.src = url;
    img.alt = `${video.video_name} 活跃缩略图`;
    img.onerror = () => figure.remove();
    const caption = document.createElement("figcaption");
    caption.textContent = basename(url).replace(".jpg", "");
    figure.append(img, caption);
    grid.appendChild(figure);
  });
}

function renderMoments(video) {
  const grid = $("momentPreviewGrid");
  grid.innerHTML = "";
  const analysis = analysisByVideoName().get(video.video_name);
  const moments = analysis?.moments || [];
  $("momentCount").textContent = `${moments.length} 个片段`;
  if (!moments.length) {
    const empty = document.createElement("p");
    empty.className = "empty-moments";
    empty.textContent = "这个样本当前没有通过最终筛选的 moments。";
    grid.appendChild(empty);
    return;
  }
  moments.forEach((moment) => {
    const article = document.createElement("article");
    article.className = "moment-preview-card";
    const thumb = String(moment.thumbnail || "").replace(/^outputs\//, "../outputs/");
    const thumbSrc = thumb.startsWith("../") ? thumb : `../${thumb}`;
    article.innerHTML = `
      <img src="${thumbSrc}" alt="${moment.person_cluster_id} 缩略图" />
      <div>
        <h3>${moment.person_cluster_id} · ${moment.social_behavior}</h3>
        <p>${formatTime(moment.start_sec)} - ${formatTime(moment.end_sec)} · score ${Number(moment.score || 0).toFixed(4)}</p>
        <p>${moment.description || ""}</p>
      </div>
    `;
    grid.appendChild(article);
  });
}

function renderDetail() {
  const videos = activityState.profile?.videos || [];
  const video = videos[activityState.selectedIndex];
  if (!video) return;
  const analysis = analysisByVideoName().get(video.video_name);
  const info = analysis?.info || {};
  $("detailTitle").textContent = video.video_name;
  $("detailRatio").textContent = percent(video.active_ratio);
  $("detailDuration").textContent = minutes(video.duration_sec);
  $("detailActive").textContent = minutes(video.active_sec);
  $("detailWindows").textContent = String(video.windows?.length || 0);
  $("detailFrames").textContent = String(info.processed_frames || 0);
  $("detailTracks").textContent = String(info.raw_track_count || 0);
  $("detailClusters").textContent = String(info.person_cluster_count || 0);
  renderTimeline(video);
  renderWindows(video);
  renderThumbs(video);
  renderMoments(video);
}

function render() {
  renderMetrics();
  renderVideoList();
  renderDetail();
}

async function init() {
  try {
    const [profile, analysis, readerFixAnalysis] = await Promise.all([
      loadJson(profilePath),
      loadJson(analysisPath),
      loadJson(readerFixAnalysisPath),
    ]);
    activityState.profile = profile;
    activityState.analysis = analysis;
    activityState.readerFixAnalysis = readerFixAnalysis;
    $("dataStatus").textContent = "已加载";
    render();
  } catch (error) {
    console.error(error);
    $("dataStatus").textContent = "加载失败";
  }
}

init();

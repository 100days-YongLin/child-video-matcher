const state = {
  data: null,
  selectedChildKey: "",
  statusFilter: "",
  searchText: "",
  sortBy: "score",
};

const $ = (id) => document.getElementById(id);
const dataPath = "../outputs/yantian_20260601_child_clip_review/child_clips.json";

function formatTime(seconds) {
  const total = Math.max(0, Math.round(Number(seconds || 0)));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function minutes(seconds) {
  return `${(Number(seconds || 0) / 60).toFixed(1)}m`;
}

function confidenceRank(confidence) {
  if (confidence === "high") return 2;
  if (confidence === "medium") return 1;
  return 0;
}

function clipUrl(path) {
  const value = String(path || "").replace(/\\/g, "/").replace(/^\/+/, "");
  return value ? `../${value}` : "";
}

function loadJson(path) {
  return fetch(path, { cache: "no-store" }).then((response) => {
    if (!response.ok) throw new Error(`${path} ${response.status}`);
    return response.json();
  });
}

function children() {
  return state.data?.children || [];
}

function momentsForChild(childKey) {
  return (state.data?.moments || []).filter((moment) => moment.childKey === childKey);
}

function filteredChildren() {
  const search = state.searchText.trim().toLowerCase();
  return children().filter((child) => {
    if (state.statusFilter && child.status !== state.statusFilter) return false;
    if (!search) return true;
    return [child.name, child.className, child.key].some((text) => String(text || "").toLowerCase().includes(search));
  });
}

function sortMoments(list) {
  const items = [...list];
  if (state.sortBy === "time") {
    items.sort((a, b) => a.startSec - b.startSec);
  } else if (state.sortBy === "confidence") {
    items.sort((a, b) => confidenceRank(b.identityConfidence) - confidenceRank(a.identityConfidence) || b.score - a.score);
  } else {
    items.sort((a, b) => b.score - a.score || a.startSec - b.startSec);
  }
  return items;
}

function renderMetrics() {
  const summary = state.data?.summary || {};
  $("metricChildren").textContent = String(summary.children || 0);
  $("metricMoments").textContent = String(summary.moments || 0);
  $("metricClips").textContent = String(summary.clips || 0);
  $("metricConfirmed").textContent = String(summary.confirmedChildren || 0);
}

function renderChildList() {
  const list = $("childList");
  list.innerHTML = "";
  const items = filteredChildren();
  $("childCountText").textContent = `${items.length} 个候选`;
  if (!items.length) {
    const empty = document.createElement("p");
    empty.className = "empty-state";
    empty.textContent = "没有符合筛选条件的儿童。";
    list.appendChild(empty);
    return;
  }

  items.forEach((child) => {
    const button = $("childButtonTemplate").content.firstElementChild.cloneNode(true);
    button.dataset.key = child.key;
    button.classList.toggle("is-active", child.key === state.selectedChildKey);
    button.querySelector(".child-name").textContent = child.name;
    button.querySelector(".child-meta").textContent = `${child.statusLabel} · ${child.momentCount} 条片段 · ${child.clipCount} 个视频`;
    button.addEventListener("click", () => {
      state.selectedChildKey = child.key;
      render();
    });
    list.appendChild(button);
  });

  if (!state.selectedChildKey || !items.some((item) => item.key === state.selectedChildKey)) {
    state.selectedChildKey = items[0]?.key || "";
  }
}

function renderSelectedChild() {
  const child = children().find((item) => item.key === state.selectedChildKey);
  const grid = $("clipGrid");
  grid.innerHTML = "";
  if (!child) {
    $("selectedChildTitle").textContent = "请选择儿童";
    $("selectedChildMeta").textContent = "左侧选择一个孩子，右侧会显示当天的 12 秒精彩片段。";
    return;
  }

  const moments = sortMoments(momentsForChild(child.key));
  $("selectedChildTitle").textContent = child.name;
  $("selectedChildMeta").textContent = `${child.statusLabel} · ${child.clipCount} 个可播放片段 · ${child.momentCount} 个候选`;

  if (!moments.length) {
    const empty = document.createElement("p");
    empty.className = "empty-state";
    empty.textContent = "这个孩子当前没有可播放的 clip。";
    grid.appendChild(empty);
    return;
  }

  moments.forEach((moment) => {
    const card = $("clipCardTemplate").content.firstElementChild.cloneNode(true);
    const video = card.querySelector("video");
    const title = card.querySelector("h3");
    const status = card.querySelector(".clip-status");
    const copy = card.querySelector(".clip-copy");
    const time = card.querySelector(".clip-time");
    const videoName = card.querySelector(".clip-video");
    const track = card.querySelector(".clip-track");
    const score = card.querySelector(".clip-score");
    const evidence = card.querySelector(".clip-evidence");

    video.src = clipUrl(moment.clip);
    title.textContent = `${moment.socialBehavior} · ${moment.videoLabel}`;
    status.textContent = moment.identityStatusLabel;
    copy.textContent = moment.description || "无行为说明";
    time.textContent = `${formatTime(moment.startSec)} - ${formatTime(moment.endSec)} · ${minutes(moment.durationSec)}`;
    videoName.textContent = moment.videoName;
    track.textContent = moment.personClusterId || "-";
    score.textContent = Number(moment.score || 0).toFixed(4);
    evidence.textContent = moment.identityEvidence || "暂无额外证据";

    if (!moment.clip) {
      status.textContent = "无 clip";
      status.classList.add("is-warn");
      video.removeAttribute("controls");
      video.poster = "";
    }
    grid.appendChild(card);
  });
}

function render() {
  renderMetrics();
  renderChildList();
  renderSelectedChild();
}

async function init() {
  try {
    state.data = await loadJson(dataPath);
    state.selectedChildKey = children()[0]?.key || "";
    $("dataStatus").textContent = "已加载";
    render();
  } catch (error) {
    console.error(error);
    $("dataStatus").textContent = "加载失败";
    $("selectedChildMeta").textContent = `未找到数据：${dataPath}`;
  }
}

$("statusFilter").addEventListener("change", (event) => {
  state.statusFilter = event.target.value;
  render();
});

$("childSearch").addEventListener("input", (event) => {
  state.searchText = event.target.value;
  render();
});

$("sortSelect").addEventListener("change", (event) => {
  state.sortBy = event.target.value;
  renderSelectedChild();
});

init();

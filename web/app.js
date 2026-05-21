const state = {
  moments: [],
  roster: [],
  summary: null,
  selected: null,
  assignments: {},
};

const $ = (id) => document.getElementById(id);
const assignmentStorageKey = "pictale-child-review-assignments-v1";
const emptyPortrait =
  "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='200' height='200'%3E%3Crect width='200' height='200' fill='%23e8ecef'/%3E%3C/svg%3E";

function basename(path) {
  return String(path || "").split(/[\\/]/).filter(Boolean).pop() || "";
}

function stripExtension(name) {
  return name.replace(/\.[^.]+$/, "");
}

function assetUrl(path, folder) {
  const name = basename(path);
  return name ? `/outputs/${folder}/${encodeURIComponent(name)}` : "";
}

function rosterFaceUrl(className, childName) {
  if (!className || !childName) return "";
  return `/outputs/roster_faces/${encodeURIComponent(`${className}-${childName}.jpg`)}`;
}

function rosterKey(className, childName) {
  return `${className}::${childName}`;
}

function childFromKey(key) {
  if (!key) return null;
  return state.roster.find((child) => child.key === key) || null;
}

function loadAssignments() {
  try {
    const parsed = JSON.parse(localStorage.getItem(assignmentStorageKey) || "{}");
    state.assignments = parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    state.assignments = {};
  }
}

function saveAssignments() {
  localStorage.setItem(assignmentStorageKey, JSON.stringify(state.assignments));
}

function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < text.length; i += 1) {
    const char = text[i];
    const next = text[i + 1];
    if (char === '"' && inQuotes && next === '"') {
      field += '"';
      i += 1;
    } else if (char === '"') {
      inQuotes = !inQuotes;
    } else if (char === "," && !inQuotes) {
      row.push(field);
      field = "";
    } else if ((char === "\n" || char === "\r") && !inQuotes) {
      if (char === "\r" && next === "\n") i += 1;
      row.push(field);
      if (row.some((value) => value.length > 0)) rows.push(row);
      row = [];
      field = "";
    } else {
      field += char;
    }
  }
  if (field || row.length) {
    row.push(field);
    rows.push(row);
  }

  const [headers, ...records] = rows;
  return records.map((record) =>
    Object.fromEntries(headers.map((header, index) => [header.trim(), record[index] || ""]))
  );
}

function normalizeMoment(row, index) {
  const videoName = basename(row.video);
  const score = Number(row.score || 0);
  const identityCandidate = row.identity_candidate || "";
  const identityConfidence = row.identity_confidence || "";
  return {
    id: `${row.anonymous_child_id}-${row.start_sec}-${index}`,
    video: row.video,
    videoName,
    videoLabel: stripExtension(videoName),
    anonymousChildId: row.anonymous_child_id,
    personClusterId: row.person_cluster_id || `C${String(row.track_id || 0).padStart(3, "0")}`,
    trackId: Number(row.track_id || 0),
    sourceTrackIds: row.source_track_ids || "",
    startSec: Number(row.start_sec || 0),
    endSec: Number(row.end_sec || 0),
    durationSec: Number(row.duration_sec || 0),
    score,
    primaryDimension: row.primary_dimension,
    primaryDimensionName: row.primary_dimension_name || row.primary_dimension,
    secondaryDimensions: row.secondary_dimensions,
    socialBehavior: row.social_behavior || "未分类",
    socialTags: row.social_tags || "",
    description: row.description,
    socialDescription: row.social_description || "",
    thumbnailUrl: assetUrl(row.thumbnail, "thumbnails"),
    clipUrl: assetUrl(row.clip, "clips"),
    notes: row.notes,
    identityCandidate,
    identityClass: row.identity_class || "",
    identityConfidence,
    identityScore: Number(row.identity_score || 0),
    identityEvidence: row.identity_evidence || "",
    identityMethod: row.identity_method || "",
    rosterFaceUrl: rosterFaceUrl(row.identity_class || "", identityCandidate),
  };
}

async function loadData() {
  const [csvResponse, rosterResponse, summaryResponse] = await Promise.all([
    fetch("/outputs/moments.csv"),
    fetch("/outputs/roster.csv").catch(() => null),
    fetch("/outputs/summary.json").catch(() => null),
  ]);
  if (!csvResponse.ok) {
    throw new Error("没有找到 outputs/moments.csv，请先运行分析脚本。");
  }
  const csvText = await csvResponse.text();
  state.moments = parseCsv(csvText).map(normalizeMoment);
  if (rosterResponse && rosterResponse.ok) {
    const rosterText = await rosterResponse.text();
    state.roster = parseCsv(rosterText).map((row) => ({
      key: rosterKey(row.class_name, row.child_name),
      className: row.class_name,
      name: row.child_name,
      faceUrl: assetUrl(row.face_path, "roster_faces"),
    }));
  }
  if (summaryResponse && summaryResponse.ok) {
    state.summary = await summaryResponse.json();
  }
}

function populateFilters() {
  const videos = [...new Set(state.moments.map((moment) => moment.videoName))];
  const dimensions = [...new Set(state.moments.map((moment) => moment.primaryDimensionName))];
  const behaviors = [...new Set(state.moments.map((moment) => moment.socialBehavior))];

  $("videoFilter").innerHTML = [
    '<option value="">全部视频</option>',
    ...videos.map((video) => `<option value="${video}">${video}</option>`),
  ].join("");

  $("dimensionFilter").innerHTML = [
    '<option value="">全部维度</option>',
    ...dimensions.map((dimension) => `<option value="${dimension}">${dimension}</option>`),
  ].join("");

  $("behaviorFilter").innerHTML = [
    '<option value="">全部行为</option>',
    ...behaviors.map((behavior) => `<option value="${behavior}">${behavior}</option>`),
  ].join("");

  populateChildFilter();
}

function childKey(moment) {
  const assigned = state.assignments[moment.id];
  if (assigned) return assigned;
  if (!moment.identityCandidate || moment.identityConfidence === "low") return "";
  return rosterKey(moment.identityClass, moment.identityCandidate);
}

function autoChildKey(moment) {
  if (!moment.identityCandidate || moment.identityConfidence === "low") return "";
  return rosterKey(moment.identityClass, moment.identityCandidate);
}

function isManuallyAssigned(moment) {
  return Boolean(state.assignments[moment.id]);
}

function identityLabel(moment) {
  const assignedChild = childFromKey(state.assignments[moment.id]);
  if (assignedChild) return `已确认 ${assignedChild.name}`;
  if (!moment.identityCandidate || moment.identityConfidence === "low") return "";
  const level = moment.identityConfidence === "high" ? "高" : "中";
  return `疑似 ${moment.identityCandidate}(${level})`;
}

function identityEvidenceText(moment) {
  const assignedChild = childFromKey(state.assignments[moment.id]);
  if (assignedChild) {
    return `本机人工确认：${assignedChild.name} · ${assignedChild.className}。`;
  }
  if (autoChildKey(moment)) {
    return moment.identityEvidence || "自动 ReID 给出了候选身份，仍需人工复核。";
  }
  return "暂无可靠自动身份；可在硬做模式下由老师确认一次，作为当天衣服/身体锚点。";
}

function childLabel(child) {
  return child.count
    ? `${child.name} · ${child.className} · ${child.count} 个片段`
    : `${child.name} · ${child.className} · 未确认片段`;
}

function selectedRosterChild() {
  const key = $("childFilter").value;
  return state.roster.find((child) => child.key === key) || null;
}

function populateChildFilter() {
  const selectedVideo = $("videoFilter").value;
  const previous = $("childFilter").value;
  const counts = new Map();

  state.moments.forEach((moment) => {
    if (selectedVideo && moment.videoName !== selectedVideo) return;
    const key = childKey(moment);
    if (!key) return;
    counts.set(key, (counts.get(key) || 0) + 1);
  });

  const children = state.roster.map((child) => ({ ...child, count: counts.get(child.key) || 0 })).sort((a, b) =>
    a.name.localeCompare(b.name, "zh-CN") || a.className.localeCompare(b.className, "zh-CN")
  );
  $("childFilter").innerHTML = [
    '<option value="">请选择儿童</option>',
    ...children.map((child) => `<option value="${child.key}">${childLabel(child)}</option>`),
  ].join("");

  if (children.some((child) => child.key === previous)) {
    $("childFilter").value = previous;
  }
  renderChildPreviews();
}

function childPreviewRows() {
  const selectedVideo = $("videoFilter").value;
  const selectedChild = $("childFilter").value;
  if (selectedChild) {
    return state.moments
      .filter((moment) => childKey(moment) === selectedChild)
      .sort((a, b) => b.score - a.score);
  }
  const bestByChild = new Map();
  state.moments.forEach((moment) => {
    if (selectedVideo && moment.videoName !== selectedVideo) return;
    const key = childKey(moment);
    if (!key) return;
    const previous = bestByChild.get(key);
    if (!previous || moment.score > previous.score) {
      bestByChild.set(key, moment);
    }
  });
  return [...bestByChild.values()].sort((a, b) =>
    `${a.identityCandidate}-${a.identityClass}`.localeCompare(`${b.identityCandidate}-${b.identityClass}`, "zh-CN")
  );
}

function renderChildPreviews() {
  const container = $("childPreviewStrip");
  if (!container) return;
  const selected = $("childFilter").value;
  const rows = childPreviewRows();
  container.innerHTML = "";

  rows.forEach((moment) => {
    const isChildPicker = !selected;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "child-preview";
    button.setAttribute("aria-pressed", String(childKey(moment) === selected));
    button.innerHTML = `
      <img src="${isChildPicker ? moment.rosterFaceUrl : moment.thumbnailUrl}" alt="${moment.identityCandidate || moment.personClusterId} 预览" />
      <strong>${isChildPicker ? moment.identityCandidate : moment.socialBehavior}</strong>
      <span>${isChildPicker ? `${moment.identityClass} · ${moment.score.toFixed(2)}` : `${formatTime(moment.startSec)} · ${moment.personClusterId}`}</span>
    `;
    button.addEventListener("click", () => {
      $("childFilter").value = childKey(moment);
      selectMoment(moment, false);
    });
    container.appendChild(button);
  });
}

function selectFirstFilteredMoment() {
  const rows = filteredMoments();
  if (rows[0]) {
    selectMoment(rows[0], false);
  } else {
    renderMoments();
  }
}

function filteredMoments() {
  const video = $("videoFilter").value;
  const child = $("childFilter").value;
  const dimension = $("dimensionFilter").value;
  const behavior = $("behaviorFilter").value;
  const minScore = Number($("scoreFilter").value);
  const trackSearch = $("trackSearch").value.trim();
  const sort = $("sortSelect").value;
  const showCandidatePool = Boolean(child && $("candidatePoolToggle")?.checked);

  const rows = state.moments.filter((moment) => {
    if (video && moment.videoName !== video) return false;
    if (child && childKey(moment) !== child) {
      if (!showCandidatePool || childKey(moment)) return false;
    }
    if (dimension && moment.primaryDimensionName !== dimension) return false;
    if (behavior && moment.socialBehavior !== behavior) return false;
    if (moment.score < minScore) return false;
    if (
      trackSearch &&
      !String(moment.trackId).includes(trackSearch) &&
      !moment.personClusterId.toLowerCase().includes(trackSearch.toLowerCase()) &&
      !moment.sourceTrackIds.includes(trackSearch) &&
      !moment.identityCandidate.toLowerCase().includes(trackSearch.toLowerCase())
    ) {
      return false;
    }
    return true;
  });

  return rows.sort((a, b) => {
    if (sort === "time") return a.startSec - b.startSec;
    if (sort === "track") return a.trackId - b.trackId || b.score - a.score;
    return b.score - a.score;
  });
}

function momentsForSelectedChild() {
  const child = $("childFilter").value;
  const video = $("videoFilter").value;
  if (child) {
    return state.moments.filter((moment) => childKey(moment) === child);
  }
  if (video) {
    return state.moments.filter((moment) => moment.videoName === video);
  }
  return state.moments;
}

function summarizeBehaviors(rows) {
  if (!rows.length) return "无可靠片段";
  const counts = new Map();
  rows.forEach((moment) => {
    counts.set(moment.socialBehavior, (counts.get(moment.socialBehavior) || 0) + 1);
  });
  return [...counts.entries()]
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0], "zh-CN"))
    .slice(0, 3)
    .map(([name, count]) => `${name} ${count}`)
    .join(" / ") || "-";
}

function renderChildSummary() {
  const child = $("childFilter").value;
  const rows = momentsForSelectedChild();
  const selected = child ? rows[0] : null;
  const rosterChild = selectedRosterChild();
  const filteredCount = filteredMoments().length;
  const behaviorText = summarizeBehaviors(rows);
  const portrait = $("childPortraitImage");
  const portraitName = $("childPortraitName");

  if (rosterChild) {
    portrait.src = rosterChild.faceUrl;
    portrait.alt = `${rosterChild.name} 大头照`;
    portraitName.textContent = `${rosterChild.name} · ${rosterChild.className}`;
  } else {
    portrait.src = emptyPortrait;
    portrait.alt = "请选择儿童";
    portraitName.textContent = "请选择儿童";
  }

  $("childSummaryName").textContent = rosterChild
    ? `${rosterChild.name} · ${rosterChild.className}`
    : selected
      ? identityLabel(selected) || selected.personClusterId
      : $("videoFilter").value
        ? `当前视频全部儿童`
        : "请选择儿童";
  $("childSummaryMoments").textContent = child ? rows.length : filteredCount;
  $("childSummaryBehaviors").textContent = behaviorText;
  $("childSummaryText").textContent = selected
    ? `已选择 ${rosterChild?.name || selected.identityCandidate}。下方展示该儿童已确认或高置信候选片段；开启硬做模式后，还会混入匿名候选池用于人工锚定。`
    : rosterChild
      ? `已选择 ${rosterChild.name}。当前没有可靠自动片段；可以打开硬做模式，从匿名候选里找衣服/体型明显对应的片段并手动确认。`
      : "先选择一个名单儿童，系统会显示该儿童的大头照，并列出与其衣服/身体 ReID 候选关联的精彩片段。";
  renderChildPreviews();
}

function updateMetrics() {
  const videos = new Set(state.moments.map((moment) => moment.videoName));
  const topScore = Math.max(0, ...state.moments.map((moment) => moment.score));
  const fallbackTrackCount = new Set(state.moments.map((moment) => `${moment.videoName}-${moment.personClusterId}`)).size;
  const trackCount =
    state.summary?.results?.length
      ? state.summary.results.reduce((sum, result) => sum + (result.info?.person_cluster_count || result.tracks?.length || 0), 0)
      : fallbackTrackCount;

  $("metricMoments").textContent = state.moments.length;
  $("metricVideos").textContent = videos.size;
  $("metricTracks").textContent = trackCount;
  $("metricTopScore").textContent = topScore.toFixed(2);
}

function renderMoments() {
  const grid = $("momentGrid");
  const rows = filteredMoments();
  renderChildSummary();
  $("scoreValue").textContent = Number($("scoreFilter").value).toFixed(2);
  $("resultCount").textContent = `${rows.length} 条结果`;

  if (!rows.length) {
    grid.innerHTML = '<div class="empty-state">没有符合当前筛选条件的候选片段</div>';
    return;
  }

  const template = $("momentTemplate");
  grid.innerHTML = "";
  rows.forEach((moment) => {
    const node = template.content.cloneNode(true);
    const card = node.querySelector(".moment-card");
    const button = node.querySelector(".thumb-button");
    const img = node.querySelector("img");
    const title = node.querySelector("h3");
    const tag = node.querySelector(".tag");
    const identity = node.querySelector(".identity-line");
    const time = node.querySelector(".time");
    const desc = node.querySelector(".desc");
    const badge = node.querySelector(".score-badge");
    const assignButton = node.querySelector(".assign-card-button");

    img.src = moment.thumbnailUrl;
    img.alt = `${moment.videoLabel} Track ${moment.trackId} 缩略图`;
    title.textContent = identityLabel(moment) || `${moment.personClusterId}`;
    tag.textContent = moment.socialBehavior;
    identity.textContent = identityEvidenceText(moment);
    time.textContent = `${formatTime(moment.startSec)} - ${formatTime(moment.endSec)} · ${moment.durationSec.toFixed(1)}s`;
    desc.textContent = moment.socialDescription || moment.description;
    badge.textContent = moment.score.toFixed(2);
    button.addEventListener("click", () => selectMoment(moment));
    assignButton.disabled = !selectedRosterChild();
    assignButton.textContent = isManuallyAssigned(moment) ? "已人工确认" : "确认给当前儿童";
    assignButton.addEventListener("click", () => {
      selectMoment(moment, false);
      assignSelectedMoment();
    });
    card.dataset.selected = state.selected?.id === moment.id ? "true" : "false";
    grid.appendChild(node);
  });
}

function selectMoment(moment, shouldScroll = true) {
  state.selected = moment;
  $("detailTitle").textContent = `${identityLabel(moment) || moment.personClusterId} · ${moment.socialBehavior}`;
  $("detailDescription").textContent = [identityEvidenceText(moment), moment.socialDescription || moment.description || moment.notes || ""].filter(Boolean).join("；");
  $("detailVideoName").textContent = moment.videoName;
  $("detailTime").textContent = `${formatTime(moment.startSec)} - ${formatTime(moment.endSec)}`;
  $("detailTrack").textContent = childKey(moment)
    ? `${identityLabel(moment)} / 匿名 ${moment.personClusterId}`
    : `匿名儿童 ${moment.personClusterId}`;
  $("detailSources").textContent = moment.sourceTrackIds || `Track ${moment.trackId}`;
  $("detailBehavior").textContent = `${moment.socialBehavior} · ${moment.primaryDimensionName}`;
  $("detailScore").textContent = moment.score.toFixed(4);

  const video = $("detailVideo");
  const image = $("detailImage");
  if (moment.clipUrl) {
    video.src = moment.clipUrl;
    video.poster = moment.thumbnailUrl;
    video.style.display = "block";
    image.style.display = "none";
  } else {
    video.removeAttribute("src");
    video.removeAttribute("poster");
    video.style.display = "none";
    image.src = moment.thumbnailUrl;
    image.style.display = "block";
  }
  updateAssignmentButtons();
  renderMoments();
  if (shouldScroll) {
    $("detailPanel").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

function updateAssignmentButtons() {
  const rosterChild = selectedRosterChild();
  const hasSelection = Boolean(state.selected);
  $("assignSelectedButton").disabled = !rosterChild || !hasSelection;
  $("removeAssignmentButton").disabled = !hasSelection || !state.assignments[state.selected.id];
}

function assignSelectedMoment() {
  const rosterChild = selectedRosterChild();
  if (!rosterChild || !state.selected) return;
  state.assignments[state.selected.id] = rosterChild.key;
  saveAssignments();
  populateChildFilter();
  $("childFilter").value = rosterChild.key;
  selectMoment(state.selected, false);
}

function removeSelectedAssignment() {
  if (!state.selected || !state.assignments[state.selected.id]) return;
  delete state.assignments[state.selected.id];
  saveAssignments();
  populateChildFilter();
  selectMoment(state.selected, false);
}

function formatTime(seconds) {
  const safe = Math.max(0, Number(seconds || 0));
  const minutes = Math.floor(safe / 60);
  const secs = Math.floor(safe % 60);
  return `${String(minutes).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function bindControls() {
  $("videoFilter").addEventListener("change", () => {
    populateChildFilter();
    selectFirstFilteredMoment();
  });

  $("childFilter").addEventListener("change", selectFirstFilteredMoment);
  $("candidatePoolToggle").addEventListener("change", selectFirstFilteredMoment);
  $("assignSelectedButton").addEventListener("click", assignSelectedMoment);
  $("removeAssignmentButton").addEventListener("click", removeSelectedAssignment);
  $("clearAssignmentsButton").addEventListener("click", () => {
    state.assignments = {};
    saveAssignments();
    populateChildFilter();
    renderMoments();
    updateAssignmentButtons();
  });

  ["dimensionFilter", "behaviorFilter", "scoreFilter", "trackSearch", "sortSelect"].forEach((id) => {
    $(id).addEventListener("input", renderMoments);
    $(id).addEventListener("change", renderMoments);
  });
}

async function init() {
  try {
    loadAssignments();
    await loadData();
    populateFilters();
    updateMetrics();
    bindControls();
    renderMoments();
    if (state.moments[0]) selectMoment(state.moments[0], false);
    window.scrollTo({ top: 0, left: 0, behavior: "instant" });
    $("dataStatus").textContent = "数据已加载";
  } catch (error) {
    $("dataStatus").textContent = "加载失败";
    $("momentGrid").innerHTML = `<div class="empty-state">${error.message}</div>`;
  }
}

init();

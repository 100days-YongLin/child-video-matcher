const state = {
  moments: [],
  roster: [],
  summary: null,
  selected: null,
  assignments: {},
};

const $ = (id) => document.getElementById(id);
const assignmentStorageKey = "pictale-child-review-assignments-v1";
const assetBase = String(window.PICTALE_ASSET_BASE || "").replace(/\/+$/, "");
const emptyPortrait =
  "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='200' height='200'%3E%3Crect width='200' height='200' fill='%23e8ecef'/%3E%3C/svg%3E";
const excludedChildKeys = new Set(["Yantian-519::严婉旖"]);

function basename(path) {
  return String(path || "").split(/[\\/]/).filter(Boolean).pop() || "";
}

function stripExtension(name) {
  return name.replace(/\.[^.]+$/, "");
}

function publicAssetUrl(path) {
  const normalized = String(path || "").replace(/\\/g, "/").replace(/^\/+/, "");
  if (!normalized) return "";
  const encodedPath = normalized.split("/").map(encodeURIComponent).join("/");
  return assetBase ? `${assetBase}/${encodedPath}` : `/${encodedPath}`;
}

function assetUrl(path, folder) {
  const normalized = String(path || "").replace(/\\/g, "/");
  if (/^https?:\/\//i.test(normalized)) return normalized;
  if (normalized.startsWith("outputs/")) {
    return publicAssetUrl(normalized);
  }
  const name = basename(path);
  return name ? publicAssetUrl(`outputs/${folder}/${name}`) : "";
}

function rosterFaceUrl(className, childName) {
  if (!className || !childName) return "";
  if (className === "Yantian-519") {
    return yantianFaceUrl(childName, "入园");
  }
  return `/outputs/roster_faces/${encodeURIComponent(`${className}-${childName}.jpg`)}`;
}

function yantianFaceUrl(childName, status) {
  if (!childName) return "";
  return publicAssetUrl(`outputs/yantian_519_checkin_faces_all/Yantian-519-${childName}-${status}.jpg`);
}

function rosterKey(className, childName) {
  return `${className}::${childName}`;
}

function childFromKey(key) {
  if (!key) return null;
  return state.roster.find((child) => child.key === key) || null;
}

function isExcludedMoment(moment) {
  return excludedChildKeys.has(childKey(moment)) || excludedChildKeys.has(candidateChildKey(moment));
}

function setPortraitImage(image, src, alt) {
  if (!image) return;
  image.onload = null;
  image.onerror = null;
  image.alt = alt;
  image.src = emptyPortrait;
  if (!src) return;
  image.onerror = () => {
    image.onerror = null;
    image.src = emptyPortrait;
  };
  image.src = src;
}

function loadAssignments() {
  state.assignments = {};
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

function parseJsonArray(value) {
  if (!value) return [];
  try {
    const parsed = JSON.parse(value);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function parseBBoxValue(value) {
  if (Array.isArray(value)) return value.map(Number);
  if (!value) return [];
  try {
    const parsed = JSON.parse(String(value));
    return Array.isArray(parsed) ? parsed.map(Number) : [];
  } catch {
    return [];
  }
}

function childNamedText(text, childName) {
  if (!text || !childName) return text || "";
  return String(text)
    .replaceAll("目标孩子", childName)
    .replaceAll("目标儿童", childName)
    .replaceAll("目标幼儿", childName);
}

function sameBBox(a, b) {
  if (!a.length || !b.length || a.length !== b.length) return false;
  return a.every((value, index) => Math.abs(Number(value) - Number(b[index])) < 2.5);
}

function normalizeMoment(row, index) {
  const videoName = basename(row.video);
  const score = Number(row.score || 0);
  const identityCandidate = row.identity_candidate || "";
  const identityConfidence = row.identity_confidence || "";
  const identityDebugCandidate = row.identity_debug_candidate || "";
  const identityDebugClass = row.identity_debug_class || "";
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
    identityDebugCandidate,
    identityDebugClass,
    identityDebugChildKey: row.identity_debug_child_key || rosterKey(identityDebugClass, identityDebugCandidate),
    identityConfidence,
    identityScore: Number(row.identity_score || 0),
    identityEvidence: row.identity_evidence || "",
    identityMethod: row.identity_method || "",
    decodeValidRatio: Number(row.decode_valid_ratio || 0),
    targetQuality: Number(row.target_quality || 0),
    visualQuality: Number(row.visual_quality || 0),
    interactionQuality: Number(row.interaction_quality || 0),
    frameGrayStd: Number(row.frame_gray_std || 0),
    frameSaturation: Number(row.frame_saturation || 0),
    rejectReason: row.reject_reason || "",
    sameFrameFrameWidth: Number(row.same_frame_frame_width || 1920),
    sameFrameFrameHeight: Number(row.same_frame_frame_height || 1080),
    sameFrameBoxCount: Number(row.same_frame_box_count || 0),
    targetBboxIdentityMatch: String(row.target_bbox_identity_match || "").toLowerCase() === "true",
    targetBoxSelectedRank: row.target_box_selected_rank || "",
    targetBoxSelectedSimilarity: Number(row.target_box_selected_similarity || 0),
    alternativeBBox: row.alternative_bbox || "",
    alternativeChildKey: row.alternative_child_key || "",
    alternativeSimilarity: Number(row.alternative_similarity || 0),
    alternativeMargin: Number(row.alternative_margin || 0),
    alternativeReason: row.alternative_reason || "",
    sameFrameAudit: parseJsonArray(row.same_frame_audit_json),
    rosterFaceUrl: rosterFaceUrl(row.identity_class || "", identityCandidate),
  };
}

function normalizeMoment(row, index) {
  const videoName = basename(row.video);
  const isChildMatch = Boolean(row.child_name && row.face_similarity);
  const score = Number(row.score || row.face_similarity || 0);
  const identityCandidate = row.identity_candidate || row.child_name || "";
  const identityConfidence = row.identity_confidence || row.confidence || "";
  const identityDebugCandidate = row.identity_debug_candidate || "";
  const identityDebugClass = row.identity_debug_class || "";
  const identityClass = row.identity_class || (row.child_name ? "Yantian-519" : "");
  const startSec = Number(row.start_sec || 0);
  const endSec = Number(row.end_sec || 0);
  const behaviorPrimary = row.behavior_primary || "";
  const behaviorLabel = row.behavior_interaction_type || behaviorPrimary || "";
  const parentCaption = row.parent_caption || "";
  const parentTitle = row.parent_title || "";
  return {
    id: `${row.anonymous_child_id || row.child_name || "child"}-${row.video_name || videoName}-${row.start_sec}-${index}`,
    dataMode: isChildMatch ? "child_face_scan_519" : "moment_review",
    video: row.video,
    videoName,
    videoLabel: stripExtension(videoName),
    anonymousChildId: row.anonymous_child_id || row.child_name || "",
    childName: row.child_name || identityCandidate,
    personClusterId: row.person_cluster_id || row.child_name || `C${String(row.track_id || 0).padStart(3, "0")}`,
    trackId: Number(row.track_id || 0),
    sourceTrackIds: row.source_track_ids || "",
    startSec,
    endSec,
    durationSec: Number(row.duration_sec || Math.max(0, endSec - startSec)),
    score,
    primaryDimension: row.primary_dimension || (isChildMatch ? "Face" : ""),
    primaryDimensionName: row.primary_dimension_name || row.primary_dimension || (isChildMatch ? "人脸匹配" : ""),
    secondaryDimensions: row.secondary_dimensions,
    socialBehavior: behaviorLabel || row.social_behavior || (isChildMatch ? `${identityConfidence || "low"} 置信` : "未分类"),
    socialTags: row.social_tags || "",
    description: parentCaption || childNamedText(behaviorPrimary, row.child_name || identityCandidate) || row.description || row.evidence || "",
    socialDescription: parentCaption || childNamedText(behaviorPrimary, row.child_name || identityCandidate) || row.social_description || row.evidence || "",
    thumbnailUrl: assetUrl(row.thumbnail, "thumbnails"),
    clipUrl: assetUrl(row.clip, "clips"),
    notes: row.notes,
    identityCandidate,
    identityClass,
    identityDebugCandidate,
    identityDebugClass,
    identityDebugChildKey: row.identity_debug_child_key || rosterKey(identityDebugClass, identityDebugCandidate),
    identityConfidence,
    identityScore: Number(row.identity_score || row.face_similarity || 0),
    identityMargin: Number(row.face_margin || 0),
    identityEvidence: row.identity_evidence || row.evidence || "",
    identityMethod: row.identity_method || (isChildMatch ? "full_video_face_scan" : ""),
    behaviorPrimary: childNamedText(behaviorPrimary, row.child_name || identityCandidate),
    behaviorLabels: parseJsonArray(row.behavior_labels),
    behaviorInteractionType: row.behavior_interaction_type || "",
    behaviorSceneSummary: childNamedText(row.behavior_scene_summary || "", row.child_name || identityCandidate),
    parentTitle,
    parentCaption,
    highlightScore: Number(row.highlight_score || 0),
    highlightLevel: row.highlight_level || "",
    behaviorConfidence: row.behavior_confidence || "",
    behaviorEvidence: childNamedText(row.behavior_evidence || "", row.child_name || identityCandidate),
    behaviorNeedsReview: String(row.behavior_needs_review || "").toLowerCase() === "true",
    decodeValidRatio: Number(row.decode_valid_ratio || 0),
    targetQuality: Number(row.target_quality || 0),
    visualQuality: Number(row.visual_quality || 0),
    interactionQuality: Number(row.interaction_quality || 0),
    frameGrayStd: Number(row.frame_gray_std || 0),
    frameSaturation: Number(row.frame_saturation || 0),
    rejectReason: row.reject_reason || "",
    sameFrameFrameWidth: Number(row.same_frame_frame_width || 1920),
    sameFrameFrameHeight: Number(row.same_frame_frame_height || 1080),
    sameFrameBoxCount: Number(row.same_frame_box_count || 0),
    targetBboxIdentityMatch: String(row.target_bbox_identity_match || "").toLowerCase() === "true",
    targetBoxSelectedRank: row.target_box_selected_rank || "",
    targetBoxSelectedSimilarity: Number(row.target_box_selected_similarity || 0),
    alternativeBBox: row.alternative_bbox || "",
    alternativeChildKey: row.alternative_child_key || "",
    alternativeSimilarity: Number(row.alternative_similarity || 0),
    alternativeMargin: Number(row.alternative_margin || 0),
    alternativeReason: row.alternative_reason || "",
    sameFrameAudit: parseJsonArray(row.same_frame_audit_json),
    rosterFaceUrl: rosterFaceUrl(identityClass, identityCandidate),
  };
}

async function loadData() {
  const cacheBust = `?v=${Date.now()}`;
  const dataCsv = await fetch(`/outputs/yantian_519_full_video_face_scan_clips/child_video_matches_behavior.csv${cacheBust}`);
  const summaryResponse = await fetch(`/outputs/yantian_519_full_video_face_scan_clips/summary.json${cacheBust}`).catch(() => null);
  if (!dataCsv.ok) {
    throw new Error("没有找到 5.19 行为分析数据，请确认 child_video_matches_behavior.csv 已部署。");
  }
  const csvText = await dataCsv.text();
  state.moments = parseCsv(csvText).map(normalizeMoment).filter((moment) => !isExcludedMoment(moment));
  state.roster = [];
  const rosterByKey = new Map(state.roster.map((child) => [child.key, child]));
  state.moments.forEach((moment) => {
    const name = moment.identityCandidate || moment.identityDebugCandidate;
    const className = moment.identityClass || moment.identityDebugClass;
    if (!name || !className) return;
    const key = rosterKey(className, name);
    if (!rosterByKey.has(key)) {
      const child = {
        key,
        className,
        name,
        faceUrl: rosterFaceUrl(className, name),
      };
      rosterByKey.set(key, child);
      state.roster.push(child);
    }
  });
  if (state.moments.some((moment) => moment.dataMode === "child_face_scan_519")) {
    const childrenByKey = new Map();
    state.moments.forEach((moment) => {
      if (!moment.identityCandidate || !moment.identityClass) return;
      const key = rosterKey(moment.identityClass, moment.identityCandidate);
      if (excludedChildKeys.has(key)) return;
      childrenByKey.set(key, {
        key,
        className: moment.identityClass,
        name: moment.identityCandidate,
        faceUrl: rosterFaceUrl(moment.identityClass, moment.identityCandidate),
      });
    });
    state.roster = [...childrenByKey.values()];
  }
  if (summaryResponse && summaryResponse.ok) {
    state.summary = await summaryResponse.json();
  }
}

function populateFilters() {
  const videos = [...new Set(state.moments.map((moment) => moment.videoName))];
  const dimensions = [...new Set(state.moments.map((moment) => moment.primaryDimensionName))];
  const behaviors = [...new Set(state.moments.map((moment) => moment.socialBehavior))];
  const isChildScan = state.moments.some((moment) => moment.dataMode === "child_face_scan_519");

  $("videoFilter").innerHTML = [
    '<option value="">全部视频</option>',
    ...videos.map((video) => `<option value="${video}">${video}</option>`),
  ].join("");

  $("dimensionFilter").innerHTML = [
    '<option value="">全部来源</option>',
    ...dimensions.map((dimension) => `<option value="${dimension}">${dimension}</option>`),
  ].join("");

  $("behaviorFilter").innerHTML = [
    '<option value="">全部类型</option>',
    ...behaviors.map((behavior) => `<option value="${behavior}">${behavior}</option>`),
  ].join("");

  $("dimensionFilter").closest(".field").style.display = isChildScan ? "none" : "";
  $("behaviorFilter").closest(".field").style.display = isChildScan ? "none" : "";

  populateChildFilter();
}

function childKey(moment) {
  if (!moment.identityCandidate || !moment.identityClass) return "";
  return rosterKey(moment.identityClass, moment.identityCandidate);
}

function candidateChildKey(moment) {
  if (childKey(moment)) return childKey(moment);
  if (!moment.identityDebugCandidate || !moment.identityDebugClass) return "";
  return rosterKey(moment.identityDebugClass, moment.identityDebugCandidate);
}

function autoChildKey(moment) {
  if (!moment.identityCandidate || !moment.identityClass) return "";
  return rosterKey(moment.identityClass, moment.identityCandidate);
}

function isManuallyAssigned(moment) {
  return Boolean(state.assignments[moment.id]);
}

function identityLabel(moment) {
  if (!moment.identityCandidate || moment.identityConfidence !== "high") return "";
  return `${moment.identityCandidate}(高置信)`;
}

function identityLabel(moment) {
  if (!moment.identityCandidate) return "";
  const confidence = moment.identityConfidence || "low";
  const score = moment.identityScore ? ` ${moment.identityScore.toFixed(3)}` : "";
  return `${moment.identityCandidate} (${confidence}${score})`;
}

function identityEvidenceText(moment, options = {}) {
  const { compact = false } = options;
  if (autoChildKey(moment)) {
    return moment.identityEvidence || "自动 ReID 给出了候选身份，仍需人工复核。";
  }
  if (compact) {
    return moment.identityDebugCandidate ? "身份未确认，保持匿名；ReID 仅作调试线索。" : "身份未确认，保持匿名。";
  }
  if (moment.identityDebugCandidate) {
    return `未确认候选：${moment.identityDebugCandidate}。${moment.identityEvidence || "该身份未达到自动确认阈值，片段保持匿名。"}`;
  }
  return moment.identityEvidence || "暂无达到家长端阈值的自动身份；该片段保持匿名。";
}

function identityEvidenceText(moment, options = {}) {
  if (moment.behaviorPrimary || moment.parentCaption) {
    const score = moment.highlightScore ? ` / 精彩度 ${moment.highlightScore.toFixed(2)}` : "";
    const level = moment.highlightLevel ? ` / ${moment.highlightLevel}` : "";
    const confidence = moment.behaviorConfidence ? ` / 行为置信 ${moment.behaviorConfidence}` : "";
    const text = moment.behaviorPrimary || moment.parentCaption;
    return options.compact ? `${text}${score}${level}${confidence}` : moment.parentCaption || text;
  }
  const confidence = moment.identityConfidence || "low";
  const score = moment.identityScore ? moment.identityScore.toFixed(3) : "-";
  const margin = moment.identityMargin ? moment.identityMargin.toFixed(3) : "-";
  if (options.compact) {
    return `${confidence} 置信 / 人脸相似度 ${score} / margin ${margin}`;
  }
  return moment.identityEvidence || `${moment.identityCandidate || "儿童"}：${confidence} 置信，人脸相似度 ${score}，margin ${margin}`;
}

function sameFrameAuditText(moment) {
  if (!moment.sameFrameBoxCount) return "";
  if (moment.alternativeBBox) {
    const child = childFromKey(moment.alternativeChildKey);
    const name = child?.name || moment.identityDebugCandidate || "所选儿童";
    return `同帧审计：目标框与疑似 ${name} 的框不一致，需人工复核。`;
  }
  if (moment.identityDebugCandidate && !moment.targetBboxIdentityMatch) {
    return "同帧审计：目标框不支持该候选身份。";
  }
  return `同帧审计：检测到 ${moment.sameFrameBoxCount} 个同帧候选框。`;
}

function qualityText(moment) {
  if (!moment.decodeValidRatio && !moment.targetQuality && !moment.visualQuality) return "";
  return [
    `解码 ${(moment.decodeValidRatio || 0).toFixed(2)}`,
    `目标 ${(moment.targetQuality || 0).toFixed(2)}`,
    `画质 ${(moment.visualQuality || 0).toFixed(2)}`,
    `互动 ${(moment.interactionQuality || 0).toFixed(2)}`,
  ].join(" · ");
}

function levelClass(level) {
  if (level === "高") return "is-high";
  if (level === "中") return "is-medium";
  if (level === "低") return "is-low";
  return "";
}

function renderDetailPill(element, text, level) {
  element.textContent = "";
  element.className = "";
  const pill = document.createElement("span");
  pill.className = ["detail-pill", levelClass(level)].filter(Boolean).join(" ");
  pill.textContent = text || "-";
  element.appendChild(pill);
}

function renderBehaviorCard(moment, parts) {
  const container = $("detailDescription");
  container.innerHTML = "";
  const caption = moment.parentCaption || moment.behaviorPrimary || parts[0] || "暂无行为观察";
  const evidence = moment.behaviorEvidence || "";
  const audit = sameFrameAuditText(moment);

  const label = document.createElement("span");
  label.className = "behavior-label";
  label.textContent = "行为观察";
  container.appendChild(label);

  const captionNode = document.createElement("p");
  captionNode.className = "behavior-caption";
  captionNode.textContent = caption;
  container.appendChild(captionNode);

  const meta = [evidence ? `依据：${evidence}` : "", audit].filter(Boolean);
  if (meta.length) {
    const evidenceNode = document.createElement("p");
    evidenceNode.className = "behavior-evidence";
    evidenceNode.textContent = meta.join("；");
    container.appendChild(evidenceNode);
  }
}

function childLabel(child) {
  if (child.count) return `${child.name} · ${child.className} · ${child.count} 个高置信片段`;
  if (child.candidateCount) return `${child.name} · ${child.className} · 暂无确认片段`;
  return `${child.name} · ${child.className} · 暂无确认片段`;
}

function childLabel(child) {
  const visible = child.count || 0;
  const total = child.candidateCount || 0;
  if (visible && total && visible !== total) return `${child.name} · ${child.className} · 当前 ${visible} / 共 ${total} 段`;
  if (visible) return `${child.name} · ${child.className} · 当前 ${visible} 段`;
  if (total) return `${child.name} · ${child.className} · 当前 0 / 共 ${total} 段`;
  return `${child.name} · ${child.className} · 暂无片段`;
}

function selectedRosterChild() {
  const selectedKey = state.selected ? childKey(state.selected) || candidateChildKey(state.selected) : "";
  const key = selectedKey || $("childFilter").value;
  return state.roster.find((child) => child.key === key) || null;
}

function confidenceAllows(moment) {
  const confidenceFilter = $("confidenceFilter")?.value || "";
  if (!confidenceFilter) return true;
  return new Set(confidenceFilter.split(",")).has(moment.identityConfidence || "");
}

function commentAllows(moment) {
  const filter = $("commentFilter")?.value || "";
  const hasComment = Boolean(moment.parentCaption || moment.behaviorPrimary);
  if (!filter) return true;
  if (filter === "commented") return hasComment;
  if (filter === "high") return hasComment && moment.highlightLevel === "高";
  if (filter === "medium-high") return hasComment && new Set(["中", "高"]).has(moment.highlightLevel);
  return true;
}

function populateChildFilter() {
  const selectedVideo = $("videoFilter").value;
  const previous = $("childFilter").value;
  const counts = new Map();

  state.moments.forEach((moment) => {
    if (selectedVideo && moment.videoName !== selectedVideo) return;
    if (!confidenceAllows(moment)) return;
    if (!commentAllows(moment)) return;
    const key = childKey(moment);
    if (!key) return;
    counts.set(key, (counts.get(key) || 0) + 1);
  });
  const candidateCounts = new Map();
  state.moments.forEach((moment) => {
    if (selectedVideo && moment.videoName !== selectedVideo) return;
    if (!commentAllows(moment)) return;
    const key = candidateChildKey(moment);
    if (!key) return;
    candidateCounts.set(key, (candidateCounts.get(key) || 0) + 1);
  });

  const children = state.roster
    .map((child) => ({ ...child, count: counts.get(child.key) || 0, candidateCount: candidateCounts.get(child.key) || 0 }))
    .sort((a, b) =>
      b.count - a.count ||
      b.candidateCount - a.candidateCount ||
      a.name.localeCompare(b.name, "zh-CN") ||
      a.className.localeCompare(b.className, "zh-CN")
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
  const bestByChild = new Map();
  state.moments.forEach((moment) => {
    if (selectedVideo && moment.videoName !== selectedVideo) return;
    if (!confidenceAllows(moment)) return;
    if (!commentAllows(moment)) return;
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

  rows.forEach((moment, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "child-preview";
    const confirmedKey = childKey(moment);
    const previewKey = confirmedKey || candidateChildKey(moment);
    const previewName = confirmedKey ? moment.identityCandidate : moment.identityDebugCandidate || moment.personClusterId;
    const previewClass = confirmedKey ? moment.identityClass : moment.identityDebugClass || "";
    const confidenceText = confirmedKey ? "高置信" : "未确认候选";
    button.setAttribute("aria-pressed", String(previewKey === selected));
    button.innerHTML = `
      <img src="${rosterFaceUrl(previewClass, previewName)}" alt="${previewName} 名单照片" />
      <strong>${previewName}</strong>
      <span>${previewClass} · ${confidenceText} · ${moment.score.toFixed(2)}</span>
    `;
    button.addEventListener("click", () => {
      $("childFilter").value = previewKey;
      selectFirstFilteredMoment();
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
  const confidenceFilter = $("confidenceFilter")?.value || "";
  const allowedConfidence = confidenceFilter ? new Set(confidenceFilter.split(",")) : null;
  const minScore = Number($("scoreFilter").value);
  const trackSearch = $("trackSearch").value.trim();
  const sort = $("sortSelect").value;
  const showCandidatePool = Boolean(child && $("candidatePoolToggle")?.checked);

  const rows = state.moments.filter((moment) => {
    if (video && moment.videoName !== video) return false;
    if (child && childKey(moment) !== child) {
      if (!showCandidatePool || candidateChildKey(moment) !== child) return false;
    }
    if (allowedConfidence && !allowedConfidence.has(moment.identityConfidence || "")) return false;
    if (!commentAllows(moment)) return false;
    if (dimension && moment.primaryDimensionName !== dimension) return false;
    if (behavior && moment.socialBehavior !== behavior) return false;
    if (moment.score < minScore) return false;
    if (
      trackSearch &&
      !String(moment.trackId).includes(trackSearch) &&
      !moment.personClusterId.toLowerCase().includes(trackSearch.toLowerCase()) &&
      !moment.sourceTrackIds.includes(trackSearch) &&
      !moment.identityCandidate.toLowerCase().includes(trackSearch.toLowerCase()) &&
      !moment.identityDebugCandidate.toLowerCase().includes(trackSearch.toLowerCase())
    ) {
      return false;
    }
    return true;
  });

  return rows.sort((a, b) => {
    if (sort === "highlight") {
      const levelRank = { 高: 3, 中: 2, 低: 1 };
      return (
        (levelRank[b.highlightLevel] || 0) - (levelRank[a.highlightLevel] || 0) ||
        (b.highlightScore || 0) - (a.highlightScore || 0) ||
        b.score - a.score
      );
    }
    if (sort === "time") return a.startSec - b.startSec;
    if (sort === "track") return a.trackId - b.trackId || b.score - a.score;
    return b.score - a.score;
  });
}

function momentsForSelectedChild() {
  const child = $("childFilter").value;
  const video = $("videoFilter").value;
  if (child) {
    const showCandidatePool = Boolean($("candidatePoolToggle")?.checked);
    return state.moments.filter((moment) => childKey(moment) === child || (showCandidatePool && candidateChildKey(moment) === child));
  }
  if (video) {
    return state.moments.filter((moment) => moment.videoName === video);
  }
  return state.moments;
}

function summarizeBehaviors(rows) {
  if (!rows.length) return "无可靠片段";
  if (rows.some((moment) => moment.dataMode === "child_face_scan_519")) {
    const counts = rows.reduce((acc, moment) => {
      const key = moment.identityConfidence || "low";
      acc[key] = (acc[key] || 0) + 1;
      return acc;
    }, {});
    return ["high", "medium", "low"]
      .filter((key) => counts[key])
      .map((key) => `${key} ${counts[key]}`)
      .join(" / ");
  }
  const counts = new Map();
  rows.forEach((moment, index) => {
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
  const entryPortrait = $("childPortraitEntryImage");
  const exitPortrait = $("childPortraitExitImage");
  const portraitName = $("childPortraitName");

  if (rosterChild) {
    const entryUrl = rosterChild.className === "Yantian-519" ? yantianFaceUrl(rosterChild.name, "入园") : rosterChild.faceUrl;
    const exitUrl = rosterChild.className === "Yantian-519" ? yantianFaceUrl(rosterChild.name, "离园") : "";
    setPortraitImage(entryPortrait, entryUrl, `${rosterChild.name} 入园照`);
    setPortraitImage(exitPortrait, exitUrl, `${rosterChild.name} 离园照`);
    portraitName.textContent = `${rosterChild.name} · ${rosterChild.className}`;
  } else {
    setPortraitImage(entryPortrait, "", "请选择儿童");
    setPortraitImage(exitPortrait, "", "请选择儿童");
    portraitName.textContent = "请选择儿童";
  }

  if ($("childSummaryName")) {
    $("childSummaryName").textContent = rosterChild
      ? `${rosterChild.name} · ${rosterChild.className}`
      : selected
        ? identityLabel(selected) || selected.personClusterId
        : $("videoFilter").value
          ? `当前视频全部儿童`
          : "请选择儿童";
  }
  if ($("childSummaryMoments")) $("childSummaryMoments").textContent = child ? rows.length : filteredCount;
  if ($("childSummaryBehaviors")) $("childSummaryBehaviors").textContent = behaviorText;
  if ($("childSummaryText")) {
    $("childSummaryText").textContent = selected
      ? `已选择 ${rosterChild?.name || selected.identityCandidate}。默认展示 high 置信度片段，可在左侧切换 high + medium 或全部。`
      : rosterChild
        ? `已选择 ${rosterChild.name}。如果默认 high 下没有结果，请切换到 high + medium 或全部排查。`
        : "先选择一个孩子，查看该孩子匹配到的视频片段。";
  }
  renderChildPreviews();
}

function updateMetrics() {
  const videos = new Set(state.moments.map((moment) => moment.videoName));
  const topScore = Math.max(0, ...state.moments.map((moment) => moment.score));
  const isChildScan = state.moments.some((moment) => moment.dataMode === "child_face_scan_519");
  const fallbackTrackCount = new Set(state.moments.map((moment) => `${moment.videoName}-${moment.personClusterId}`)).size;
  const trackCount =
    isChildScan
      ? new Set(state.moments.map((moment) => childKey(moment))).size
      :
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
    grid.innerHTML = '<div class="empty-state">没有符合当前筛选条件的匹配片段</div>';
    return;
  }

  const template = $("momentTemplate");
  grid.innerHTML = "";
  rows.forEach((moment, index) => {
    const node = template.content.cloneNode(true);
    const card = node.querySelector(".moment-card");
    const button = node.querySelector(".thumb-button");
    const img = node.querySelector("img");
    const nameBadge = document.createElement("span");
    const title = node.querySelector("h3");
    const tag = node.querySelector(".tag");
    const identity = node.querySelector(".identity-line");
    const quality = node.querySelector(".quality-line");
    const metaLine = node.querySelector(".moment-meta-line");
    const time = node.querySelector(".time");
    const desc = node.querySelector(".desc");
    const badge = node.querySelector(".score-badge");
    const assignButton = node.querySelector(".assign-card-button");

    img.src = moment.thumbnailUrl;
    img.alt = `${moment.videoLabel} ${moment.identityCandidate || moment.personClusterId} 匹配缩略图`;
    img.loading = index < 12 ? "eager" : "lazy";
    img.decoding = "async";
    nameBadge.className = "name-badge";
    nameBadge.textContent = moment.identityCandidate || moment.childName || moment.personClusterId;
    button.appendChild(nameBadge);
    title.textContent = moment.parentTitle || identityLabel(moment) || `${moment.personClusterId}`;
    tag.textContent = moment.socialBehavior;
    identity.textContent = moment.parentCaption || moment.behaviorPrimary || moment.socialDescription || moment.description || "";
    quality.textContent = "";
    metaLine.innerHTML = "";
    [
      moment.highlightLevel ? `精彩度 ${moment.highlightScore ? moment.highlightScore.toFixed(2) : moment.highlightLevel}` : "",
      moment.highlightLevel || "",
      moment.behaviorConfidence ? `行为置信 ${moment.behaviorConfidence}` : "",
    ].filter(Boolean).forEach((text) => {
      const chip = document.createElement("span");
      chip.className = "moment-chip";
      chip.textContent = text;
      metaLine.appendChild(chip);
    });
    time.textContent = `${formatTime(moment.startSec)} - ${formatTime(moment.endSec)} · ${moment.durationSec.toFixed(1)}s`;
    desc.textContent = moment.behaviorEvidence ? `依据：${moment.behaviorEvidence}` : "";
    badge.textContent = moment.score.toFixed(2);
    card.tabIndex = 0;
    card.setAttribute("role", "button");
    card.setAttribute("aria-label", `${title.textContent}，点击查看详情`);
    card.addEventListener("click", () => selectMoment(moment));
    card.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault();
      selectMoment(moment);
    });
    assignButton.disabled = true;
    assignButton.textContent = "全自动模式";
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
  $("detailTitle").textContent = moment.parentTitle
    ? `${moment.parentTitle} · ${identityLabel(moment) || moment.personClusterId}`
    : `${identityLabel(moment) || moment.personClusterId} · ${moment.identityMethod === "full_video_face_scan" ? "人脸匹配" : moment.socialBehavior}`;
  const detailParts =
    moment.parentCaption || moment.behaviorPrimary
      ? [moment.parentCaption || moment.behaviorPrimary, moment.behaviorEvidence ? `依据：${moment.behaviorEvidence}` : "", sameFrameAuditText(moment)]
      : [identityEvidenceText(moment), sameFrameAuditText(moment), moment.socialDescription || moment.description || moment.notes || ""];
  renderBehaviorCard(moment, detailParts.filter(Boolean));
  $("detailVideoName").textContent = moment.videoName;
  $("detailTime").textContent = `${formatTime(moment.startSec)} - ${formatTime(moment.endSec)}`;
  $("detailTrack").textContent = childKey(moment)
    ? `${identityLabel(moment)}`
    : `儿童 ${moment.personClusterId}`;
  $("detailSources").textContent = moment.dataMode === "child_face_scan_519" ? "绿色框为定位到的人脸位置" : (moment.sourceTrackIds || `Track ${moment.trackId}`);
  $("detailBehavior").textContent = moment.dataMode === "child_face_scan_519" ? "全视频人脸扫描" : `${moment.socialBehavior} · ${moment.primaryDimensionName}`;
  $("detailScore").textContent = moment.score.toFixed(4);
  const highlightText = moment.highlightLevel
    ? `${moment.highlightLevel}${moment.highlightScore ? ` · ${moment.highlightScore.toFixed(2)}` : ""}`
    : "-";
  renderDetailPill($("detailQuality"), highlightText, moment.highlightLevel);
  renderDetailPill($("detailFrameQuality"), moment.behaviorConfidence || "-", moment.behaviorConfidence);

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
  renderAuditOverlay(moment);
  updateAssignmentButtons();
  renderMoments();
  if (shouldScroll) {
    $("detailPanel").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

function renderAuditOverlay(moment) {
  const overlay = $("auditOverlay");
  if (!overlay) return;
  overlay.innerHTML = "";
  const boxes = Array.isArray(moment.sameFrameAudit) ? moment.sameFrameAudit : [];
  if (!boxes.length) return;
  const frameWidth = moment.sameFrameFrameWidth || 1920;
  const frameHeight = moment.sameFrameFrameHeight || 1080;
  const alternativeBBox = parseBBoxValue(moment.alternativeBBox);
  boxes.forEach((box) => {
    const bbox = parseBBoxValue(box.bbox);
    if (bbox.length !== 4) return;
    const node = document.createElement("div");
    node.className = "audit-box";
    if (box.is_target_match) node.classList.add("is-target");
    if (sameBBox(bbox, alternativeBBox)) node.classList.add("is-alternative");
    node.style.left = `${(bbox[0] / frameWidth) * 100}%`;
    node.style.top = `${(bbox[1] / frameHeight) * 100}%`;
    node.style.width = `${((bbox[2] - bbox[0]) / frameWidth) * 100}%`;
    node.style.height = `${((bbox[3] - bbox[1]) / frameHeight) * 100}%`;
    const label = document.createElement("span");
    label.className = "audit-label";
    const rank = box.selected_child_rank ? ` · 选中#${box.selected_child_rank}` : "";
    const margin = Number(box.margin || 0).toFixed(3);
    label.textContent = `${box.is_target_match ? "目标" : "同帧"} · ${box.top_child_name || "候选"}${rank} · m ${margin}`;
    node.appendChild(label);
    overlay.appendChild(node);
  });
}

function updateAssignmentButtons() {
  const rosterChild = selectedRosterChild();
  const hasSelection = Boolean(state.selected);
  $("assignSelectedButton").disabled = !rosterChild || !hasSelection;
  $("removeAssignmentButton").disabled = !hasSelection || !state.assignments[state.selected.id];
}

function assignSelectedMoment() {
  return;
}

function removeSelectedAssignment() {
  return;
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

  $("confidenceFilter").addEventListener("change", () => {
    populateChildFilter();
    selectFirstFilteredMoment();
  });
  $("commentFilter").addEventListener("change", () => {
    populateChildFilter();
    selectFirstFilteredMoment();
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
    selectFirstFilteredMoment();
    window.scrollTo({ top: 0, left: 0, behavior: "instant" });
    $("dataStatus").textContent = "数据已加载";
  } catch (error) {
    $("dataStatus").textContent = "加载失败";
    $("momentGrid").innerHTML = `<div class="empty-state">${error.message}</div>`;
  }
}

init();

/**
 * dpstat 可视化前端
 * ------------------------------------------------------------------
 * 流程：选择视频 -> POST /api/analyze 上传 -> 轮询 /api/progress/<id>
 *      -> 拿到结果 -> 建联选单 -> Canvas 画曲线 -> 随视频时间同步游标
 */

(() => {
  "use strict";

  // ---------------- DOM ----------------
  const fileInput     = document.getElementById("fileInput");
  const profileSelect = document.getElementById("profileSelect");
  const statusText    = document.getElementById("statusText");
  const progressBar   = document.getElementById("progressBar");
  const progressFill  = document.getElementById("progressFill");

  const video        = document.getElementById("video");
  const overlay      = document.getElementById("overlay");
  const placeholder  = document.getElementById("videoPlaceholder");
  const videoError   = document.getElementById("videoError");
  const playBtn      = document.getElementById("playBtn");
  const seek         = document.getElementById("seek");
  const timeLabel    = document.getElementById("timeLabel");
  const showSkeleton = document.getElementById("showSkeleton");
  const muteChk      = document.getElementById("muteChk");
  const scoreBox     = document.getElementById("scoreBox");

  const lmSelect   = document.getElementById("landmarkSelect");
  const jSelect    = document.getElementById("jointSelect");

  // 顶栏 / 图表头新增控件
  const topLmIndex    = document.getElementById("topLmIndex");
  const topLmIndexBtn = document.getElementById("topLmIndexBtn");
  const lmIndex       = document.getElementById("lmIndex");
  const lmIndexBtn    = document.getElementById("lmIndexBtn");
  const segmentSelect = document.getElementById("segmentSelect");

  const charts = {
    pos:    { canvas: document.getElementById("chartPos"),    kind: "pos" },
    angle:  { canvas: document.getElementById("chartAngle"),  kind: "angle" },
    angvel: { canvas: document.getElementById("chartAngVel"), kind: "angvel" },
    angacc: { canvas: document.getElementById("chartAngAcc"), kind: "angacc" },
  };

  // ---------------- 状态 ----------------
  let DATA = null;            // 分析结果
  let currentTime = 0;        // 当前视频时间（秒）
  let objectUrl = null;
  let skeletonCache = null;   // { name: [ {x,y} ... ] } 便于绘制
  let SEGMENTS = [];          // 动作切分结果 [{start, end, label}]
  let segMode = "auto";       // none | auto | manual

  const COLORS = [
    "#4f8cff", "#ef4444", "#22c55e", "#f59e0b", "#a855f7",
    "#06b6d4", "#ec4899", "#84cc16", "#f97316", "#6366f1",
  ];

  // 骨架连接（MediaPipe 33 点常用连接）
  const POSE_CONNECTIONS = [
    [0,1],[1,2],[2,3],[3,7],[0,4],[4,5],[5,6],[6,8],[9,10],
    [11,12],[11,13],[13,15],[15,17],[15,19],[15,21],[17,19],
    [12,14],[14,16],[16,18],[16,20],[16,22],[18,20],
    [11,23],[12,24],[23,24],
    [23,25],[25,27],[27,29],[27,31],[29,31],
    [24,26],[26,28],[28,30],[28,32],[30,32],
  ];

  // ---------------- 工具 ----------------
  const fmt = (n, d = 2) => (n === null || n === undefined || Number.isNaN(n))
    ? "—" : Number(n).toFixed(d);

  function setStatus(text) { statusText.textContent = text; }

  function showProgress(on, pct = 0) {
    progressBar.classList.toggle("hidden", !on);
    progressFill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
  }

  // ---------------- 视频加载（独立于分析） ----------------
  function showVideoError(msg) {
    videoError.textContent = msg;
    videoError.classList.remove("hidden");
    placeholder.classList.add("hidden");
  }

  function hideVideoError() {
    videoError.classList.add("hidden");
    videoError.textContent = "";
  }

  function loadVideoFile(file) {
    hideVideoError();

    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
      objectUrl = null;
    }

    // 先尝试用 object URL 本地播放
    objectUrl = URL.createObjectURL(file);
    video.src = objectUrl;
    video.load();

    placeholder.classList.add("hidden");
    setStatus(`已加载：${file.name}`);
  }

  // 视频出错：编码不被浏览器支持、文件损坏、路径失效等
  video.addEventListener("error", () => {
    const err = video.error;
    let codeText = "未知错误";
    if (err) {
      switch (err.code) {
        case 1: codeText = "加载被中止 (MEDIA_ERR_ABORTED)"; break;
        case 2: codeText = "网络错误 (MEDIA_ERR_NETWORK)"; break;
        case 3: codeText = "解码失败 (MEDIA_ERR_DECODE)，文件可能损坏"; break;
        case 4: codeText = "编码/格式不被浏览器支持 (MEDIA_ERR_SRC_NOT_SUPPORTED)"; break;
      }
    }
    showVideoError(
      `视频无法播放\n${codeText}\n\n` +
      `可能原因：\n` +
      `· 浏览器不支持该视频编码（如 H.265/HEVC、部分 AVI/MKV）\n` +
      `· 文件损坏或不是有效视频\n\n` +
      `建议：转换为 H.264 编码的 MP4 后重试。`
    );
    setStatus("视频无法播放");
    playBtn.disabled = true;
    seek.disabled = true;
  });

  // 元数据就绪：此时才能拿到 duration，启用控制条
  video.addEventListener("loadedmetadata", () => {
    hideVideoError();
    playBtn.disabled = false;
    seek.disabled = false;

    const dur = isFinite(video.duration) ? video.duration : 0;
    seek.min = 0;
    seek.max = dur || 100;
    seek.value = 0;
    timeLabel.textContent = `${fmt(0)} / ${fmt(dur)} s`;

    // 视频尺寸信息，便于排查
    setStatus(`视频就绪 ${video.videoWidth}×${video.videoHeight} · ${fmt(dur, 2)}s`);
  });

  // 可播放
  video.addEventListener("canplay", () => {
    hideVideoError();
    if (playBtn.disabled) playBtn.disabled = false;
    if (seek.disabled) seek.disabled = false;
  });

  // 播放失败（多为浏览器自动播放策略或解码问题）
  video.addEventListener("stalled", () => setStatus("视频加载停滞，缓冲中 ..."));
  video.addEventListener("suspend", () => { /* 正常事件，忽略 */ });

  // 自动播放被拦截、解码错误等，play() 返回的 Promise 会 reject
  function safePlay() {
    const p = video.play();
    if (p && typeof p.catch === "function") {
      p.catch((err) => {
        setStatus("播放被阻止");
        showVideoError(
          `无法开始播放：${err.name}\n\n` +
          `浏览器可能阻止了自动播放，或视频编码不受支持。\n` +
          `可尝试勾选「静音」后再播放。`
        );
      });
    }
  }

  // ---------------- 上传与分析 ----------------
  fileInput.addEventListener("change", async (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    await analyzeFile(file);
  });

  async function analyzeFile(file) {
    resetView();

    // ---- 1. 先加载视频，保证能播放（与后端分析完全解耦） ----
    loadVideoFile(file);

    // ---- 2. 再上传分析（后台进行，不阻塞播放） ----
    let taskId;
    try {
      const profile = profileSelect.value || "generic";
      const resp = await fetch(`/api/analyze?profile=${encodeURIComponent(profile)}&smooth=5`, {
        method: "POST",
        headers: { "Content-Type": "video/mp4" },
        body: file,
      });
      const json = await resp.json();
      if (!resp.ok || !json.ok) throw new Error(json.error || `HTTP ${resp.status}`);
      taskId = json.task_id;
    } catch (err) {
      // 分析失败不影响视频播放
      setStatus("视频可播放 · 分析上传失败");
      showProgress(false);
      console.error("上传失败：", err);
      return;
    }

    showProgress(true, 5);
    pollProgress(taskId);
  }

  async function pollProgress(taskId) {
    let lastPct = 0;
    while (true) {
      let json;
      try {
        const resp = await fetch(`/api/progress/${taskId}`);
        json = await resp.json();
        if (!resp.ok || !json.ok) throw new Error(json.error || `HTTP ${resp.status}`);
      } catch (err) {
        setStatus("视频可播放 · 分析状态查询失败");
        showProgress(false);
        console.error("查询失败：", err);
        return;
      }

      const pct = Math.max(lastPct, json.progress || 0);
      lastPct = pct;
      showProgress(true, pct);
      setStatus(`${json.message || "分析中"} ${pct}%`);

      if (json.status === "done") {
        showProgress(false);
        onAnalysisReady(json.result);
        return;
      }
      if (json.status === "error") {
        showProgress(false);
        setStatus("视频可播放 · 分析失败");
        console.error("分析失败：", json.error);
        return;
      }
      await new Promise((r) => setTimeout(r, 400));
    }
  }

  // ---------------- 结果就绪 ----------------
  function resetView() {
    // 注意：这里只重置「分析结果」相关状态，
    // 不禁用播放控件——播放能力由视频自身加载状态决定。
    DATA = null;
    skeletonCache = null;
    SEGMENTS = [];
    lmSelect.innerHTML = "";
    jSelect.innerHTML = "";
    scoreBox.classList.remove("show");
    scoreBox.innerHTML = "";
    renderFeedback(null);
    for (const key in charts) clearCanvas(charts[key].canvas);
    clearCanvas(overlay);
  }

  function onAnalysisReady(data) {
    if (!data || !data.angles) {
      setStatus("视频可播放 · 无有效分析结果");
      return;
    }
    DATA = data;

    buildSkeletonCache();
    buildSelectors();
    renderScore(data.score);
    renderFeedback(data.feedback);

    // 注意：不重置视频进度、不改 seek.max——
    // 视频进度条由视频自身时长控制，用户可能已在播放中。
    // seek.max 仅在视频还没拿到时长时才用分析时长兜底。
    const vdur = isFinite(video.duration) ? video.duration : 0;
    if (!vdur && data.duration) {
      seek.max = data.duration;
    }

    // 默认勾选几个有代表性的项，避免空白
    selectDefaults();

    // 按当前切分模式计算结果
    segMode = segmentSelect.value || "auto";
    computeSegments();

    // 以当前视频时间为准刷新，而不是强制归零
    const t = video.currentTime || 0;
    currentTime = t;
    redrawAll();
    drawOverlay(t);
    updateTimeLabel(t);

    setStatus("分析完成 · 可播放");
  }

  function buildSkeletonCache() {
    const names = DATA.landmark_names;
    const lm = DATA.landmarks;
    const frames = [];
    for (let i = 0; i < DATA.num_frames; i++) {
      const pts = [];
      for (const n of names) {
        const o = lm[n];
        pts.push({ x: o.x[i], y: o.y[i] });
      }
      frames.push(pts);
    }
    skeletonCache = { names, frames };
  }

  function buildSelectors() {
    // 关键点：按名称列表
    lmSelect.innerHTML = "";
    DATA.landmark_names.forEach((name, idx) => {
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = DATA.landmark_names_cn[name] || name;
      opt.dataset.color = COLORS[idx % COLORS.length];
      lmSelect.appendChild(opt);
    });

    // 关节：只列主要关节，避免 13 项太杂
    const primary = [
      "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
      "left_hip", "right_hip", "left_knee", "right_knee",
      "left_ankle", "right_ankle",
    ];
    jSelect.innerHTML = "";
    let ci = 0;
    for (const j of DATA.joint_names) {
      if (!primary.includes(j)) continue;
      const opt = document.createElement("option");
      opt.value = j;
      opt.textContent = DATA.joint_names_cn[j] || j;
      opt.dataset.color = COLORS[ci % COLORS.length];
      ci++;
      jSelect.appendChild(opt);
    }

    // 事件只绑定一次，避免多次分析后监听器累积
    if (!buildSelectors._bound) {
      lmSelect.addEventListener("change", redrawAll);
      jSelect.addEventListener("change", () => {
        // 自动计数依赖所选关节，关节变化时重算切分
        if (segMode === "auto") computeSegments();
        else redrawAll();
      });
      buildSelectors._bound = true;
    }
  }

  function selectDefaults() {
    const wantLm = ["left_wrist", "right_wrist", "left_ankle", "right_ankle"];
    [...lmSelect.options].forEach((o) => {
      if (wantLm.includes(o.value)) o.selected = true;
    });
    const wantJ = ["left_knee", "right_knee"];
    [...jSelect.options].forEach((o) => {
      if (wantJ.includes(o.value)) o.selected = true;
    });
  }

  // ---------------- 关键点 index 定位 ----------------
  // landmark_names 是 33 个名字的数组，数组下标即 MediaPipe 的 index
  function indexToLandmarkName(index) {
    if (!DATA || !DATA.landmark_names) return null;
    if (!Number.isInteger(index) || index < 0) return null;
    return DATA.landmark_names[index] || null;
  }

  /**
   * 按 index 选中关键点并定位。
   * @param {number} index 0-32
   * @param {HTMLInputElement} sourceInput 触发来源输入框（用于回填规范值）
   */
  function selectLandmarkByIndex(index, sourceInput) {
    if (!DATA) {
      setStatus("请先加载视频并等待分析完成");
      return;
    }
    const name = indexToLandmarkName(index);
    if (!name) {
      setStatus(`index ${index} 无效（有效范围 0-${DATA.landmark_names.length - 1}）`);
      return;
    }

    // 在 select 中选中该项
    let found = false;
    for (const opt of lmSelect.options) {
      if (opt.value === name) {
        opt.selected = true;
        found = true;
      }
    }
    if (!found) {
      setStatus(`关键点 ${name} 不在可选项内`);
      return;
    }

    // 回填两个输入框，保持一致
    if (sourceInput) sourceInput.value = String(index);
    if (sourceInput !== topLmIndex) topLmIndex.value = String(index);
    if (sourceInput !== lmIndex) lmIndex.value = String(index);

    const cn = DATA.landmark_names_cn[name] || name;
    setStatus(`已定位 index ${index} · ${cn}（${name}）`);
    redrawAll();
  }

  // 解析输入框的 index 值
  function readIndexInput(input) {
    const raw = (input.value || "").trim();
    if (raw === "") return null;
    const n = Number(raw);
    if (!Number.isFinite(n) || !Number.isInteger(n)) return null;
    return n;
  }

  // 顶栏：输入框回车 / 定位按钮
  topLmIndexBtn.addEventListener("click", () => {
    selectLandmarkByIndex(readIndexInput(topLmIndex), topLmIndex);
  });
  topLmIndex.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      selectLandmarkByIndex(readIndexInput(topLmIndex), topLmIndex);
    }
  });

  // 图表头：同样功能
  lmIndexBtn.addEventListener("click", () => {
    selectLandmarkByIndex(readIndexInput(lmIndex), lmIndex);
  });
  lmIndex.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      selectLandmarkByIndex(readIndexInput(lmIndex), lmIndex);
    }
  });

  // ---------------- 动作切分 ----------------
  /**
   * 基于某个关节角度曲线做迟滞阈值计数，返回 [{start,end,label}]。
   * 与后端 features.rep_count_from_angle 思路一致：
   *   角度降到 low 以下 → 标记“进入动作”，回升到 high 以上 → 记一次完整动作。
   * 这里额外记录每次的首尾帧，用于切分与在图上标注。
   */
  function segmentByAngle(series, lowThr, highThr, fps) {
    const segs = [];
    if (!series || !series.length) return segs;

    let down = false;
    let downStart = -1;
    let minIdx = -1;

    for (let i = 0; i < series.length; i++) {
      const a = series[i];
      if (a === null || a === undefined || Number.isNaN(a)) continue;

      if (!down && a <= lowThr) {
        down = true;
        downStart = i;
        minIdx = i;
      } else if (down) {
        if (minIdx < 0 || a < series[minIdx]) minIdx = i;
        if (a >= highThr) {
          segs.push({
            start: downStart / fps,
            end: i / fps,
            label: `#${segs.length + 1}`,
          });
          down = false;
          downStart = -1;
          minIdx = -1;
        }
      }
    }
    return segs;
  }

  /**
   * 按当前模式重新计算切分。
   * auto   : 选一个主关节做自动计数
   * manual : 用当前选中的关节手动给个区间（简化为整段 + 标注）
   * none   : 清空
   */
  function computeSegments() {
    SEGMENTS = [];
    if (!DATA || segMode === "none") {
      redrawAll();
      return;
    }

    const fps = DATA.fps || 30;

    if (segMode === "auto") {
      // 优先用关节选择里勾选的第一个；没有就用左膝
      let joint = [...jSelect.selectedOptions].map((o) => o.value)[0];
      if (!joint) joint = "left_knee";
      const series = DATA.angles[joint];
      if (!series) {
        setStatus("该关节无角度数据，无法自动计数");
        redrawAll();
        return;
      }

      // 自适应阈值：按该曲线的有效取值范围取 25% / 75% 分位点
      const vals = series.filter((v) => v !== null && v !== undefined && !Number.isNaN(v));
      if (vals.length < 2) {
        setStatus("角度数据过少，无法自动计数");
        redrawAll();
        return;
      }
      vals.sort((a, b) => a - b);
      const q = (p) => vals[Math.floor((vals.length - 1) * p)];
      const lo = q(0.25);
      const hi = q(0.75);
      // 阈值留一点迟滞余量
      const span = hi - lo;
      if (span < 5) {
        setStatus("该关节动作幅度过小，无法自动计数");
        redrawAll();
        return;
      }
      const lowThr = lo + span * 0.15;
      const highThr = hi - span * 0.15;

      SEGMENTS = segmentByAngle(series, lowThr, highThr, fps);
      setStatus(`自动计数：${SEGMENTS.length} 次（${DATA.joint_names_cn[joint] || joint}）`);
    } else if (segMode === "manual") {
      // 手动区间：以 0 ~ 视频时长作为整段，便于用户对照
      const dur = DATA.duration || 0;
      SEGMENTS = [{ start: 0, end: dur, label: "全段" }];
      setStatus("手动区间：当前为整段，可拖动进度条对照");
    }

    redrawAll();
  }

  segmentSelect.addEventListener("change", () => {
    segMode = segmentSelect.value || "none";
    computeSegments();
  });

  function renderScore(score) {
    if (!score) return;
    const bad = score.total_score < 75;
    const items = (score.items || [])
      .map((it) => `<span class="item">${it.name}: <b>${fmt(it.score, 0)}</b></span>`)
      .join("");
    scoreBox.innerHTML =
      `<div>总分 <span class="total ${bad ? "bad" : ""}">${fmt(score.total_score, 1)}</span>` +
      ` · ${score.level}</div><div class="items">${items}</div>`;
    scoreBox.classList.add("show");
  }

  // ---------------- 动作规范性反馈 ----------------
  function escapeHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  function renderFeedback(fb) {
    const badge = document.getElementById("verdictBadge");
    const vtext = document.getElementById("verdictText");
    const empty = document.getElementById("feedbackEmpty");
    const content = document.getElementById("feedbackContent");
    const issueList = document.getElementById("issueList");
    const passList = document.getElementById("passList");
    const issueCount = document.getElementById("issueCount");
    const passCount = document.getElementById("passCount");

    // 无结果
    if (!fb) {
      badge.className = "badge idle";
      badge.textContent = "待分析";
      vtext.textContent = "加载视频并完成分析后，这里会给出动作是否标准及原因";
      empty.classList.remove("hidden");
      empty.textContent = "暂无评估结果";
      content.classList.add("hidden");
      return;
    }

    // 无法评估
    if (fb.level === "无法评估") {
      badge.className = "badge bad";
      badge.textContent = "无法评估";
      vtext.textContent = fb.summary || "";
      empty.classList.remove("hidden");
      empty.textContent = fb.summary || "未检测到有效动作";
      content.classList.add("hidden");
      return;
    }

    // 徽章
    let cls = "standard", label = fb.verdict || "评估完成";
    if (!fb.is_standard) {
      cls = fb.total_score < 45 ? "bad" : "warn";
      label = fb.verdict || "动作不够标准";
    }
    badge.className = `badge ${cls}`;
    badge.textContent = label;

    vtext.textContent =
      `总分 ${fmt(fb.total_score, 1)}（${fb.level}）· ${fb.summary || ""}`;

    empty.classList.add("hidden");
    content.classList.remove("hidden");

    // 问题列表
    const issues = fb.issues || [];
    issueCount.textContent = issues.length;
    if (issues.length === 0) {
      issueList.innerHTML = `<li class="list-empty">未发现明显问题，动作规范。</li>`;
    } else {
      issueList.innerHTML = issues.map((it) => {
        const sev = it.severity === "high" ? "high" : "";
        const metric = (it.value !== null && it.value !== undefined)
          ? `<div class="metric">当前 ${fmt(it.value, 1)} · 理想 ${escapeHtml(it.ideal)} · 得分 ${fmt(it.score, 0)}</div>`
          : `<div class="metric">理想 ${escapeHtml(it.ideal)} · 得分 ${fmt(it.score, 0)}</div>`;
        const tip = it.tip ? `<div class="tip">${escapeHtml(it.tip)}</div>` : "";
        return `<li class="issue-item ${sev}">
          <div class="issue-top">
            <span class="area">${escapeHtml(it.area)}</span>
            <span class="problem">${escapeHtml(it.problem)}</span>
          </div>
          ${metric}
          ${tip}
        </li>`;
      }).join("");
    }

    // 达标项
    const passes = fb.passed || [];
    passCount.textContent = passes.length;
    if (passes.length === 0) {
      passList.innerHTML = `<li class="list-empty">暂无特别突出的达标项。</li>`;
    } else {
      passList.innerHTML = passes.map((it) => `
        <li class="pass-item">
          <span class="area">${escapeHtml(it.area)}</span>
          <span>${escapeHtml(it.rule)}</span>
          <span class="score">${fmt(it.score, 0)}</span>
        </li>`).join("");
    }
  }

  // ---------------- 视频控制 ----------------
  playBtn.addEventListener("click", () => {
    // 只要能播放就允许，不依赖分析结果
    if (video.paused) safePlay();
    else video.pause();
  });

  video.addEventListener("play", () => { playBtn.textContent = "❚❚ 暂停"; });
  video.addEventListener("pause", () => { playBtn.textContent = "▶ 播放"; });
  video.addEventListener("ended", () => { playBtn.textContent = "▶ 播放"; });

  muteChk.addEventListener("change", () => {
    video.muted = muteChk.checked;
  });

  // 时间更新：视频播放始终有效；只有存在分析结果时才联动曲线游标
  video.addEventListener("timeupdate", () => {
    const t = video.currentTime;
    currentTime = t;
    seek.value = t;
    updateTimeLabel(t);
    drawOverlay(t);           // 骨架（若已加载结果）
    if (DATA) updateChartsCursor();
  });

  seek.addEventListener("input", () => {
    const t = parseFloat(seek.value) || 0;
    video.currentTime = t;
    currentTime = t;
    updateTimeLabel(t);
  });

  // 拖动进度条后，等 seeked 再刷新（此时帧实际已跳转）
  video.addEventListener("seeked", () => {
    const t = video.currentTime;
    currentTime = t;
    updateTimeLabel(t);
    drawOverlay(t);
    if (DATA) updateChartsCursor();
  });

  showSkeleton.addEventListener("change", () => drawOverlay(currentTime));

  function updateTimeLabel(t) {
    // 时长优先用视频自身；分析未完成时也能正确显示
    let dur = video.duration;
    if (!isFinite(dur) || dur <= 0) dur = DATA ? DATA.duration : 0;
    timeLabel.textContent = `${fmt(t)} / ${fmt(dur)} s`;
  }

  // 仅重绘曲线游标（不重算骨架以外的内容）
  function updateChartsCursor() {
    redrawAll();
  }

  // ---------------- Canvas 基础设施 ----------------
  function fitCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width * dpr));
    const h = Math.max(1, Math.floor(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w: rect.width, h: rect.height };
  }

  function clearCanvas(canvas) {
    const { ctx, w, h } = fitCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
  }

  // 绘图区边距
  const PAD = { l: 42, r: 10, t: 10, b: 20 };

  function plotArea(w, h) {
    return {
      x0: PAD.l,
      y0: PAD.t,
      x1: w - PAD.r,
      y1: h - PAD.b,
      w: w - PAD.l - PAD.r,
      h: h - PAD.t - PAD.b,
    };
  }

  function drawAxes(ctx, area, tMax, yMin, yMax, yLabel) {
    ctx.strokeStyle = "#2a2f3a";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(area.x0, area.y0);
    ctx.lineTo(area.x0, area.y1);
    ctx.lineTo(area.x1, area.y1);
    ctx.stroke();

    ctx.fillStyle = "#8b93a7";
    ctx.font = "10px sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    // Y 刻度
    const ticks = 4;
    for (let i = 0; i <= ticks; i++) {
      const v = yMin + (yMax - yMin) * (i / ticks);
      const y = area.y1 - (area.h * i) / ticks;
      ctx.fillText(shortNum(v), area.x0 - 5, y);
      ctx.strokeStyle = "#1e222b";
      ctx.beginPath();
      ctx.moveTo(area.x0, y);
      ctx.lineTo(area.x1, y);
      ctx.stroke();
    }

    // X 刻度
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const xt = 5;
    for (let i = 0; i <= xt; i++) {
      const tv = (tMax * i) / xt;
      const x = area.x0 + (area.w * i) / xt;
      ctx.fillText(`${tv.toFixed(1)}s`, x, area.y1 + 4);
    }

    if (yLabel) {
      ctx.save();
      ctx.translate(10, area.y0 + area.h / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillStyle = "#8b93a7";
      ctx.fillText(yLabel, 0, 0);
      ctx.restore();
    }
  }

  function shortNum(v) {
    if (Math.abs(v) >= 1000) return (v / 1000).toFixed(1) + "k";
    if (Math.abs(v) >= 100) return v.toFixed(0);
    if (Math.abs(v) >= 10) return v.toFixed(1);
    return v.toFixed(2);
  }

  // ---------------- 曲线数据组织 ----------------
  function getSeries(kind, key) {
    if (!DATA) return null;
    switch (kind) {
      case "pos": {
        const o = DATA.landmarks[key];
        return o ? { x: o.x, y: o.y } : null;
      }
      case "angle": return DATA.angles[key];
      case "angvel": return DATA.angular_velocity[key];
      case "angacc": return DATA.angular_acceleration[key];
      default: return null;
    }
  }

  function selectedOptions(sel) {
    return [...sel.selectedOptions].map((o) => ({
      value: o.value,
      label: o.textContent,
      color: o.dataset.color || "#4f8cff",
    }));
  }

  // ---------------- 绘制单个图表 ----------------
  function drawChart(cfg) {
    const { canvas, kind } = cfg;
    const { ctx, w, h } = fitCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    if (!DATA) return;

    const area = plotArea(w, h);
    const tMax = DATA.duration || 1;

    // 收集要画的线
    const lines = [];
    if (kind === "pos") {
      // 位置图：每个选中点画 x 和 y 两条线（实线=x，虚线=y）
      for (const opt of selectedOptions(lmSelect)) {
        const s = getSeries("pos", opt.value);
        if (!s) continue;
        lines.push({ data: s.x, color: opt.color, dash: [], label: `${opt.label}.x` });
        lines.push({ data: s.y, color: opt.color, dash: [4, 3], label: `${opt.label}.y` });
      }
    } else {
      for (const opt of selectedOptions(jSelect)) {
        const s = getSeries(kind, opt.value);
        if (!s) continue;
        lines.push({ data: s, color: opt.color, dash: [], label: opt.label });
      }
    }

    const yLabelMap = {
      pos: "归一化坐标",
      angle: "角度 (°)",
      angvel: "角速度 (°/s)",
      angacc: "角加速度 (°/s²)",
    };

    if (lines.length === 0) {
      drawAxes(ctx, area, tMax, 0, 1, yLabelMap[kind]);
      ctx.fillStyle = "#8b93a7";
      ctx.font = "12px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(kind === "pos" ? "请选择关键点" : "请选择关节",
                   area.x0 + area.w / 2, area.y0 + area.h / 2);
      return;
    }

    // 计算 Y 范围
    let yMin = Infinity, yMax = -Infinity;
    for (const ln of lines) {
      for (const v of ln.data) {
        if (v === null || v === undefined) continue;
        if (v < yMin) yMin = v;
        if (v > yMax) yMax = v;
      }
    }
    if (!isFinite(yMin) || !isFinite(yMax)) { yMin = 0; yMax = 1; }
    if (yMin === yMax) { yMin -= 1; yMax += 1; }
    const padY = (yMax - yMin) * 0.08;
    yMin -= padY; yMax += padY;

    drawAxes(ctx, area, tMax, yMin, yMax, yLabelMap[kind]);

    // 动作切分区间：交替底色 + 顶部分界标签
    if (SEGMENTS.length) {
      const pxPerSec = area.w / tMax;
      ctx.save();
      ctx.beginPath();
      ctx.rect(area.x0, area.y0, area.w, area.h);
      ctx.clip();
      SEGMENTS.forEach((s, i) => {
        const x0 = area.x0 + s.start * pxPerSec;
        const x1 = area.x0 + s.end * pxPerSec;
        // 交替浅色底
        ctx.fillStyle = i % 2 === 0
          ? "rgba(79,140,255,.10)"
          : "rgba(34,197,94,.10)";
        ctx.fillRect(x0, area.y0, Math.max(1, x1 - x0), area.h);

        // 区间起止竖线
        ctx.strokeStyle = "rgba(79,140,255,.45)";
        ctx.lineWidth = 1;
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.moveTo(x0, area.y0);
        ctx.lineTo(x0, area.y1);
        ctx.stroke();
      });
      ctx.restore();

      // 顶部标签（不被裁剪）
      ctx.font = "9px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      SEGMENTS.forEach((s, i) => {
        const x0 = area.x0 + s.start * pxPerSec;
        ctx.fillStyle = "rgba(180,205,255,.9)";
        ctx.fillText(s.label, x0 + 2, area.y0 + 1);
      });
    }

    // 画每条线
    const T = DATA.num_frames;
    ctx.save();
    ctx.beginPath();
    ctx.rect(area.x0, area.y0, area.w, area.h);
    ctx.clip();

    for (const ln of lines) {
      ctx.strokeStyle = ln.color;
      ctx.lineWidth = 1.5;
      ctx.setLineDash(ln.dash);
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < T; i++) {
        const v = ln.data[i];
        if (v === null || v === undefined) { started = false; continue; }
        const x = area.x0 + (DATA.t[i] / tMax) * area.w;
        const y = area.y1 - ((v - yMin) / (yMax - yMin)) * area.h;
        if (!started) { ctx.moveTo(x, y); started = true; }
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.restore();

    // 图例
    ctx.font = "10px sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    let lx = area.x0 + 6;
    let ly = area.y0 + 4;
    for (const ln of lines) {
      ctx.fillStyle = ln.color;
      ctx.fillRect(lx, ly + 2, 12, 2);
      ctx.fillStyle = "#c9d1e0";
      ctx.fillText(ln.label, lx + 16, ly - 1);
      ly += 13;
      if (ly > area.y0 + area.h - 14) { ly = area.y0 + 4; lx += 90; }
    }

    // 游标竖线
    if (currentTime >= 0) {
      const cx = area.x0 + (Math.min(currentTime, tMax) / tMax) * area.w;
      ctx.strokeStyle = "rgba(255,255,255,.55)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, area.y0);
      ctx.lineTo(cx, area.y1);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  // ---------------- 全部重绘 ----------------
  function redrawAll() {
    for (const key in charts) drawChart(charts[key]);
  }

  // 更新游标：无分析结果时只画骨架，不碰曲线
  function updateCursor(t) {
    currentTime = t;
    if (DATA) redrawAll();
    drawOverlay(t);
  }

  // ---------------- 视频骨架叠加 ----------------
  function drawOverlay(t) {
    const { ctx, w, h } = fitCanvas(overlay);
    ctx.clearRect(0, 0, w, h);
    if (!DATA || !skeletonCache || !showSkeleton.checked) return;

    // 视频按 object-fit: contain 绘制，需要计算实际显示区域
    const vw = video.videoWidth || 1;
    const vh = video.videoHeight || 1;
    const scale = Math.min(w / vw, h / vh);
    const dw = vw * scale;
    const dh = vh * scale;
    const ox = (w - dw) / 2;
    const oy = (h - dh) / 2;

    // 定位帧索引
    const idx = Math.min(DATA.num_frames - 1,
      Math.max(0, Math.round(t * DATA.fps)));
    const pts = skeletonCache.frames[idx];
    if (!pts) return;

    const toPx = (p) => {
      if (p.x === null || p.y === null) return null;
      return { x: ox + p.x * dw, y: oy + p.y * dh };
    };

    // 连线
    ctx.strokeStyle = "rgba(0, 230, 118, .9)";
    ctx.lineWidth = 2;
    for (const [a, b] of POSE_CONNECTIONS) {
      const pa = toPx(pts[a]);
      const pb = toPx(pts[b]);
      if (!pa || !pb) continue;
      ctx.beginPath();
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
      ctx.stroke();
    }

    // 点
    for (const p of pts) {
      const q = toPx(p);
      if (!q) continue;
      ctx.beginPath();
      ctx.arc(q.x, q.y, 3, 0, Math.PI * 2);
      ctx.fillStyle = "#ff3b30";
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }

  // ---------------- 窗口尺寸变化 ----------------
  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      redrawAll();
      drawOverlay(currentTime);
    }, 120);
  });

  // ---------------- 启动 ----------------
  setStatus("就绪");
  showProgress(false);
})();

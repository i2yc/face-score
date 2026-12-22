// 颜值打分 · 纯前端 AI 几何美学评分
// Google MediaPipe Face Landmarker（478 个 3D 关键点 + blendshapes），全部在浏览器本地运行。

const MP_VERSION = "1.5.0";
const MP_ESM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@" + MP_VERSION + "/vision_bundle.mjs";
const MP_WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@" + MP_VERSION + "/wasm";
const MP_MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const MAX_SIDE = 1024;

const $ = (id) => document.getElementById(id);
const els = {
  home: $("home"), loading: $("loading"), error: $("error"), result: $("result"),
  btnCamera: $("btnCamera"), btnAlbum: $("btnAlbum"),
  btnRetryCamera: $("btnRetryCamera"), btnRetryAlbum: $("btnRetryAlbum"),
  inputCamera: $("inputCamera"), inputAlbum: $("inputAlbum"),
  modelStatus: $("modelStatus"), modelStatusText: $("modelStatusText"),
  loadingPreview: $("loadingPreview"), loadingText: $("loadingText"),
  errorTitle: $("errorTitle"), errorText: $("errorText"),
  photoCanvas: $("photoCanvas"), overlayCanvas: $("overlayCanvas"),
  btnToggle: $("btnToggleLandmarks"), toggleText: $("toggleText"), legend: $("legend"),
  ringFg: $("ringFg"), scoreNum: $("scoreNum"), badge: $("badge"), comment: $("comment"),
  poseNote: $("poseNote"), subs: $("subs"), btnAgain: $("btnAgain"),
};

// ---------------------------------------------------------------- 模型加载
let landmarkerPromise = null;
let mpModule = null;

function setModelStatus(state, text) {
  els.modelStatus.classList.remove("ready", "loading", "error");
  if (state) els.modelStatus.classList.add(state);
  els.modelStatusText.textContent = text;
}

async function createLandmarker() {
  setModelStatus("loading", "正在加载 AI 模型（首次约需几秒）…");
  if (!mpModule) mpModule = await import(/* @vite-ignore */ MP_ESM);
  const { FaceLandmarker, FilesetResolver } = mpModule;
  const fileset = await FilesetResolver.forVisionTasks(MP_WASM);
  const opts = (delegate) => ({
    baseOptions: { modelAssetPath: MP_MODEL, delegate },
    runningMode: "IMAGE",
    numFaces: 3,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true,
    minFaceDetectionConfidence: 0.5,
  });
  let lm;
  try {
    lm = await FaceLandmarker.createFromOptions(fileset, opts("GPU"));
  } catch (e) {
    console.warn("GPU delegate 不可用，改用 CPU", e);
    lm = await FaceLandmarker.createFromOptions(fileset, opts("CPU"));
  }
  setModelStatus("ready", "AI 模型已就绪 · 本地分析");
  return lm;
}

function getLandmarker() {
  if (!landmarkerPromise) {
    landmarkerPromise = createLandmarker().catch((e) => {
      landmarkerPromise = null;
      setModelStatus("error", "AI 模型加载失败，请检查网络后重试");
      throw e;
    });
  }
  return landmarkerPromise;
}

// 空闲时预加载模型，加快首次测分
if ("requestIdleCallback" in window) {
  requestIdleCallback(() => getLandmarker().catch(() => {}), { timeout: 3000 });
} else {
  setTimeout(() => getLandmarker().catch(() => {}), 1200);
}

// ---------------------------------------------------------------- 图片读取（处理 EXIF 方向 + 限制尺寸）
async function fileToCanvas(file) {
  let source = null;
  let revoke = null;
  // 优先 createImageBitmap：现代 Safari / Chrome 默认按 EXIF 方向摆正
  if (typeof createImageBitmap === "function") {
    try {
      source = await createImageBitmap(file, { imageOrientation: "from-image" });
    } catch (e1) {
      try { source = await createImageBitmap(file); } catch (e2) { source = null; }
    }
  }
  if (!source) {
    // 兜底：<img> 元素解码，浏览器会自动应用 EXIF 方向
    const url = URL.createObjectURL(file);
    revoke = () => URL.revokeObjectURL(url);
    try {
      const img = new Image();
      img.src = url;
      if (img.decode) await img.decode();
      else await new Promise((res, rej) => { img.onload = res; img.onerror = rej; });
      source = img;
    } catch (e) {
      revoke();
      throw new Error("decode");
    }
  }
  const sw = source.width || source.naturalWidth;
  const sh = source.height || source.naturalHeight;
  if (!sw || !sh) { if (revoke) revoke(); throw new Error("decode"); }
  const scale = Math.min(1, MAX_SIDE / Math.max(sw, sh));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(sw * scale));
  canvas.height = Math.max(1, Math.round(sh * scale));
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
  if (source.close) source.close();
  if (revoke) revoke();
  return canvas;
}

// ---------------------------------------------------------------- 几何工具
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
// 高斯相似度：value 偏离 ideal 越远得分越低（0~1）
const gauss = (value, ideal, sigma) => Math.exp(-0.5 * Math.pow((value - ideal) / sigma, 2));

// 关键点索引（MediaPipe 478 点）
const IDX = {
  foreheadTop: 10, chin: 152,
  browMid: 9, noseBridgeTop: 168, noseTip: 1, subnasale: 2,
  eyeL_out: 33, eyeL_in: 133, eyeL_top: 159, eyeL_bot: 145,
  eyeR_in: 362, eyeR_out: 263, eyeR_top: 386, eyeR_bot: 374,
  browL_mid: 105, browR_mid: 334, browL_out: 70, browR_out: 300, browL_in: 107, browR_in: 336,
  cheekL: 234, cheekR: 454,
  mouthL: 61, mouthR: 291, lipTop: 0, lipUpperIn: 13, lipLowerIn: 14, lipBot: 17,
  jawL: 172, jawR: 397, jawL2: 136, jawR2: 365, jawL3: 150, jawR3: 379,
  noseL: 129, noseR: 358, templeL: 127, templeR: 356,
  irisL: 468, irisR: 473,
};

// ---------------------------------------------------------------- 评分计算
function analyze(canvas, result) {
  const W = canvas.width, H = canvas.height;
  // 多人脸时取最大的一张
  let faceIdx = 0, bestArea = -1;
  result.faceLandmarks.forEach((lms, i) => {
    let minX = 1, maxX = 0, minY = 1, maxY = 0;
    for (const p of lms) { minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x); minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y); }
    const area = (maxX - minX) * (maxY - minY);
    if (area > bestArea) { bestArea = area; faceIdx = i; }
  });
  const raw = result.faceLandmarks[faceIdx];
  // 转为像素坐标
  const P = raw.map((p) => ({ x: p.x * W, y: p.y * H, z: (p.z || 0) * W }));
  const g = (k) => P[IDX[k]];

  // 以双眼中心连线估计头部倾斜角（roll），旋转到水平坐标系
  const eyeLc = mid(g("eyeL_out"), g("eyeL_in"));
  const eyeRc = mid(g("eyeR_in"), g("eyeR_out"));
  const roll = Math.atan2(eyeRc.y - eyeLc.y, eyeRc.x - eyeLc.x);
  const c = mid(eyeLc, eyeRc);
  const cos = Math.cos(-roll), sin = Math.sin(-roll);
  const R = P.map((p) => {
    const dx = p.x - c.x, dy = p.y - c.y;
    return { x: c.x + dx * cos - dy * sin, y: c.y + dx * sin + dy * cos, z: p.z };
  });
  const r = (k) => R[IDX[k]];

  // 面部中线：取中轴关键点 x 的中位数
  const axisKeys = ["foreheadTop", "browMid", "noseBridgeTop", "noseTip", "subnasale", "lipTop", "chin"];
  const axisXs = axisKeys.map((k) => r(k).x).sort((a, b) => a - b);
  const midX = axisXs[Math.floor(axisXs.length / 2)];

  const faceW = Math.abs(r("cheekR").x - r("cheekL").x);
  const faceH = Math.abs(r("chin").y - r("foreheadTop").y);

  // ---------- 1. 面部对称度
  const pairs = [
    ["eyeL_out", "eyeR_out"], ["eyeL_in", "eyeR_in"], ["eyeL_top", "eyeR_top"], ["eyeL_bot", "eyeR_bot"],
    ["browL_mid", "browR_mid"], ["browL_out", "browR_out"], ["browL_in", "browR_in"],
    ["cheekL", "cheekR"], ["templeL", "templeR"], ["noseL", "noseR"],
    ["mouthL", "mouthR"], ["jawL", "jawR"], ["jawL2", "jawR2"], ["jawL3", "jawR3"],
  ];
  if (R.length > 473) pairs.push(["irisL", "irisR"]);
  let asymSum = 0;
  for (const [a, b] of pairs) {
    const dl = Math.abs(r(a).x - midX), dr = Math.abs(r(b).x - midX);
    const horiz = Math.abs(dl - dr) / ((dl + dr) / 2 + 1e-6);
    const vert = Math.abs(r(a).y - r(b).y) / (faceH + 1e-6);
    asymSum += horiz * 0.6 + vert * 2.2;
  }
  const asym = asymSum / pairs.length;
  const symQ = Math.exp(-asym / 0.16);

  // ---------- 2. 三庭比例（上庭：额顶→眉间；中庭：眉间→鼻底；下庭：鼻底→下巴）
  const yTop = r("foreheadTop").y, yBrow = r("browMid").y, yNose = r("subnasale").y, yChin = r("chin").y;
  const upper = Math.abs(yBrow - yTop), middle = Math.abs(yNose - yBrow), lower = Math.abs(yChin - yNose);
  const thirdsSum = upper + middle + lower + 1e-6;
  const thirds = [upper / thirdsSum, middle / thirdsSum, lower / thirdsSum];
  // 网格模型的额顶点略低于发际线，按经验理想比例校准
  const idealThirds = [0.205, 0.385, 0.41];
  const thirdsDev = Math.sqrt(thirds.reduce((s, v, i) => s + Math.pow(v - idealThirds[i], 2), 0) / 3);
  const thirdsQ = Math.exp(-thirdsDev / 0.065);

  // ---------- 3. 五眼比例
  const leftSide = r("cheekL").x < r("cheekR").x;
  const outerL = leftSide ? r("cheekL") : r("cheekR");
  const outerR = leftSide ? r("cheekR") : r("cheekL");
  const eLo = leftSide ? r("eyeL_out") : r("eyeR_out");
  const eLi = leftSide ? r("eyeL_in") : r("eyeR_in");
  const eRi = leftSide ? r("eyeR_in") : r("eyeL_in");
  const eRo = leftSide ? r("eyeR_out") : r("eyeL_out");
  const seg = [
    Math.abs(eLo.x - outerL.x),
    Math.abs(eLi.x - eLo.x),
    Math.abs(eRi.x - eLi.x),
    Math.abs(eRo.x - eRi.x),
    Math.abs(outerR.x - eRo.x),
  ];
  const eyeW = (seg[1] + seg[3]) / 2 + 1e-6;
  const fifths = seg.map((s) => s / eyeW); // 以眼宽为 1
  // 理想：外侧间距 ≈ 0.8~1 眼宽，两眼间距 ≈ 1 眼宽
  const fifthsDev =
    Math.abs(fifths[2] - 1.0) * 0.9 +
    Math.abs(fifths[1] - fifths[3]) * 0.8 +
    Math.abs((fifths[0] + fifths[4]) / 2 - 0.9) * 0.5 +
    Math.abs(fifths[0] - fifths[4]) * 0.5;
  const fifthsQ = Math.exp(-fifthsDev / 0.6);

  // ---------- 5. 表情与气色
  const bs = {};
  const blends = result.faceBlendshapes && result.faceBlendshapes[faceIdx];
  if (blends && blends.categories) for (const cat of blends.categories) bs[cat.categoryName] = cat.score;
  const smile = ((bs.mouthSmileLeft || 0) + (bs.mouthSmileRight || 0)) / 2;
  const blink = ((bs.eyeBlinkLeft || 0) + (bs.eyeBlinkRight || 0)) / 2;
  const frown = ((bs.mouthFrownLeft || 0) + (bs.mouthFrownRight || 0)) / 2 + (bs.browDownLeft || 0) * 0.3 + (bs.browDownRight || 0) * 0.3;
  const jawOpen = bs.jawOpen || 0;

  // 像素亮度 / 清晰度（仅取面部区域）
  const px = pixelStats(canvas, P);

  // ---------- 4. 五官协调度
  const eyeLRatio = dist(r("eyeL_out"), r("eyeL_in")) / (dist(r("eyeL_top"), r("eyeL_bot")) + 1e-6);
  const eyeRRatio = dist(r("eyeR_out"), r("eyeR_in")) / (dist(r("eyeR_top"), r("eyeR_bot")) + 1e-6);
  const eyeRatio = (eyeLRatio + eyeRRatio) / 2;
  const mouthW = dist(r("mouthL"), r("mouthR"));
  const mouthToFace = mouthW / (faceW + 1e-6);
  const upperLip = dist(r("lipTop"), r("lipUpperIn"));
  const lowerLip = dist(r("lipLowerIn"), r("lipBot"));
  const lipRatio = lowerLip / (upperLip + 1e-6);
  const jawW = dist(r("jawL"), r("jawR"));
  const jawToFace = jawW / (faceW + 1e-6);
  const faceRatio = faceH / (faceW + 1e-6); // 脸长宽比
  const qEye = gauss(eyeRatio, 3.2, 1.0) * (1 - 0.35 * clamp(smile, 0, 1)) + 0.35 * clamp(smile, 0, 1);
  const qMouth = gauss(mouthToFace, 0.43, 0.09) * (1 - 0.5 * clamp(smile, 0, 1)) + 0.5 * clamp(smile, 0, 1) * gauss(mouthToFace, 0.52, 0.1);
  const qLip = gauss(Math.log(Math.max(lipRatio, 0.05)), Math.log(1.6), 0.5);
  const qJaw = gauss(jawToFace, 0.78, 0.12);
  const qFace = gauss(faceRatio, 1.38, 0.2);
  const harmonyQ = qEye * 0.24 + qMouth * 0.22 + qLip * 0.16 + qJaw * 0.2 + qFace * 0.18;

  const smileQ = clamp(smile / 0.55, 0, 1);
  const openQ = clamp(1 - blink / 0.6, 0, 1);
  const calmQ = clamp(1 - frown / 0.5, 0, 1);
  const brightQ = gauss(px.brightness, 0.62, 0.2);
  const contrastQ = clamp(px.contrast / 0.2, 0, 1);
  const sharpQ = clamp(px.sharpness / 9, 0, 1);
  const glowQ = brightQ * 0.4 + contrastQ * 0.25 + sharpQ * 0.35;
  const exprQ = smileQ * 0.3 + openQ * 0.2 + calmQ * 0.1 + glowQ * 0.4;

  // ---------- 头部偏转（yaw）：鼻尖相对两颊中点的偏移
  const cheekMidX = (r("cheekL").x + r("cheekR").x) / 2;
  const yaw = (r("noseTip").x - cheekMidX) / (faceW / 2 + 1e-6);
  const faceFrac = faceW / W;

  // ---------- 映射到友好的分数区间
  const toScore = (q, base, span) => Math.round(clamp(base + span * clamp(q, 0, 1), 60, 99));
  const subs = [
    { key: "sym", name: "面部对称度", en: "Symmetry", q: symQ, score: toScore(symQ, 76, 23) },
    { key: "thirds", name: "三庭比例", en: "Vertical Thirds", q: thirdsQ, score: toScore(thirdsQ, 76, 23) },
    { key: "fifths", name: "五眼比例", en: "Horizontal Fifths", q: fifthsQ, score: toScore(fifthsQ, 76, 23) },
    { key: "harmony", name: "五官协调度", en: "Feature Harmony", q: harmonyQ, score: toScore(harmonyQ, 76, 23) },
    { key: "expr", name: "表情与气色", en: "Expression & Glow", q: exprQ, score: toScore(exprQ, 76, 23) },
  ];
  const overallQ = symQ * 0.26 + thirdsQ * 0.18 + fifthsQ * 0.18 + harmonyQ * 0.22 + exprQ * 0.16;
  const overall = Math.round(clamp(74 + 24 * overallQ, 65, 99));

  const metrics = {
    asym, thirds, fifths, eyeRatio, mouthToFace, lipRatio, jawToFace, faceRatio,
    smile, blink, jawOpen, brightness: px.brightness, sharpness: px.sharpness, yaw, faceFrac,
    harmonyParts: { qEye, qMouth, qLip, qJaw, qFace }, glowQ, roll,
  };
  return {
    overall, subs, metrics, faceIdx, faceCount: result.faceLandmarks.length,
    rotated: R, roll, center: c, midX, landmarksPx: P,
  };
}

function pixelStats(canvas, P) {
  const W = canvas.width, H = canvas.height;
  let minX = W, maxX = 0, minY = H, maxY = 0;
  for (const p of P) { minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x); minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y); }
  minX = Math.floor(clamp(minX, 0, W - 1)); maxX = Math.ceil(clamp(maxX, 1, W));
  minY = Math.floor(clamp(minY, 0, H - 1)); maxY = Math.ceil(clamp(maxY, 1, H));
  const w = Math.max(2, maxX - minX), h = Math.max(2, maxY - minY);
  let data;
  try {
    data = canvas.getContext("2d", { willReadFrequently: true }).getImageData(minX, minY, w, h).data;
  } catch (e) {
    return { brightness: 0.6, contrast: 0.2, sharpness: 9 };
  }
  const lum = new Float32Array(w * h);
  let sum = 0;
  for (let i = 0, j = 0; i < data.length; i += 4, j++) {
    const l = (0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2]) / 255;
    lum[j] = l; sum += l;
  }
  const mean = sum / lum.length;
  let varSum = 0;
  for (let j = 0; j < lum.length; j++) varSum += (lum[j] - mean) * (lum[j] - mean);
  const contrast = Math.sqrt(varSum / lum.length);
  // 拉普拉斯方差作为清晰度
  let lapSum = 0, lapSq = 0, n = 0;
  const step = Math.max(1, Math.floor(Math.min(w, h) / 220));
  for (let y = step; y < h - step; y += step) {
    for (let x = step; x < w - step; x += step) {
      const i = y * w + x;
      const lap = 4 * lum[i] - lum[i - step] - lum[i + step] - lum[i - step * w] - lum[i + step * w];
      lapSum += lap; lapSq += lap * lap; n++;
    }
  }
  const lapMean = n ? lapSum / n : 0;
  const lapVar = n ? lapSq / n - lapMean * lapMean : 0;
  return { brightness: mean, contrast, sharpness: Math.sqrt(Math.max(lapVar, 0)) * 255 };
}

// ---------------------------------------------------------------- 文案
function level(score) {
  if (score >= 93) return "非常出色";
  if (score >= 88) return "很棒";
  if (score >= 82) return "不错";
  return "自然耐看";
}

function subDescription(sub, m) {
  const pct = (v) => (v * 100).toFixed(0);
  switch (sub.key) {
    case "sym": {
      const a = pct(m.asym);
      if (sub.score >= 92) return "左右眼、眉、嘴角与下颌到中线的距离高度一致，对称感很强（偏差约 " + a + "%）。";
      if (sub.score >= 85) return "左右五官基本对称，只有细微差异，反而显得自然生动（偏差约 " + a + "%）。";
      return "左右略有差异，可能受拍摄角度、表情或发型影响，换个正面角度会更对称（偏差约 " + a + "%）。";
    }
    case "thirds": {
      const t = m.thirds.map((v) => v.toFixed(2)).join(" : ");
      if (sub.score >= 90) return "上庭、中庭、下庭比例协调，纵向分割匀称（实测 " + t + "）。";
      if (sub.score >= 83) return "三庭比例接近均衡，整体纵向比例舒服（实测 " + t + "）。";
      return "三庭比例略有侧重，额头或刘海、下巴角度会影响测量（实测 " + t + "）。";
    }
    case "fifths": {
      const f = "两眼间距约为眼宽的 " + m.fifths[2].toFixed(2) + " 倍";
      if (sub.score >= 90) return "眼宽、眼距与两侧留白比例均衡，横向分布和谐，" + f + "。";
      if (sub.score >= 83) return "五眼比例整体协调，" + f + "，横向观感自然。";
      return "横向比例有些个人特色，" + f + "，侧脸角度也会影响结果。";
    }
    case "harmony": {
      const e = m.eyeRatio.toFixed(1);
      if (sub.score >= 90) return "眼型长宽比（约 " + e + "）、唇形比例与下颌轮廓彼此呼应，五官搭配精致。";
      if (sub.score >= 83) return "眼型（长宽比约 " + e + "）、唇形与脸型轮廓搭配协调，整体和谐。";
      return "五官各有特点，组合出独特的个人风格（眼型长宽比约 " + e + "）。";
    }
    case "expr": {
      const parts = [];
      if (m.smile > 0.35) parts.push("笑容明亮有感染力");
      else if (m.smile > 0.12) parts.push("嘴角带着淡淡笑意");
      else parts.push("表情自然放松");
      if (m.blink < 0.3) parts.push("眼神有神");
      if (m.brightness > 0.5 && m.brightness < 0.82) parts.push("光线均匀");
      else if (m.brightness <= 0.5) parts.push("照片偏暗，光线再亮一点会更好");
      if (m.sharpness < 5) parts.push("照片略模糊");
      return parts.join("，") + "。";
    }
  }
  return "";
}

function badgeFor(res) {
  const sorted = [...res.subs].sort((a, b) => b.score - a.score);
  const top = sorted[0].key;
  const m = res.metrics;
  if (m.smile > 0.4) return "阳光亲和 ☀️";
  if (res.overall >= 95) return "氛围感天花板 ✨";
  if (top === "sym" || top === "harmony") return res.overall >= 88 ? "精致骨相 💎" : "立体耐看 🌿";
  if (top === "expr") return "清透有神 💧";
  if (top === "thirds" || top === "fifths") return "比例优越 📐";
  return "清透耐看 🌸";
}

function commentary(res) {
  const sorted = [...res.subs].sort((a, b) => b.score - a.score);
  const [t1, t2] = sorted;
  const m = res.metrics;
  const praise = {
    sym: "左右面部对称度出色，五官分布平衡",
    thirds: "三庭比例匀称，纵向分割恰到好处",
    fifths: "五眼比例协调，横向布局舒服",
    harmony: "眼、唇与下颌轮廓搭配精致，五官协调度高",
    expr: "神态自然、气色清透",
  };
  const second = {
    sym: "对称感",
    thirds: "三庭比例",
    fifths: "五眼比例",
    harmony: "五官协调度",
    expr: "表情与气色",
  };
  let s = "你最突出的是" + t1.name + "（" + t1.score + " 分）：" + praise[t1.key] + "；";
  s += second[t2.key] + "同样" + level(t2.score) + "（" + t2.score + " 分）。";
  if (m.smile > 0.4) s += "灿烂的笑容让整张脸更有亲和力和感染力，很加分！";
  else if (m.smile > 0.12) s += "嘴角微微上扬，多了一份温柔的氛围感。";
  else if (m.blink < 0.3) s += "平静的神情显得从容耐看，试试微笑会更有感染力哦。";
  else s += "整体气质自然，放松下来会更上镜。";
  if (res.overall >= 93) s += " 综合来看，这是一张很有高级感的照片。";
  else if (res.overall >= 86) s += " 综合来看，整体形象清爽耐看，很有辨识度。";
  else s += " 综合来看，你有自己独特的气质，自信就是最好的滤镜。";
  return s;
}

// ---------------------------------------------------------------- 绘制
let showLandmarks = false;
let lastAnalysis = null;
let lastCanvas = null;

function drawPhoto(canvas) {
  const pc = els.photoCanvas;
  pc.width = canvas.width; pc.height = canvas.height;
  pc.getContext("2d").drawImage(canvas, 0, 0);
  const oc = els.overlayCanvas;
  oc.width = canvas.width; oc.height = canvas.height;
}

// 将“旋转校正坐标系”中的点转回原图像素坐标
function unrotate(pt, center, roll) {
  const cos = Math.cos(roll), sin = Math.sin(roll);
  const dx = pt.x - center.x, dy = pt.y - center.y;
  return { x: center.x + dx * cos - dy * sin, y: center.y + dx * sin + dy * cos };
}

function drawOverlay() {
  const oc = els.overlayCanvas;
  const ctx = oc.getContext("2d");
  ctx.clearRect(0, 0, oc.width, oc.height);
  if (!showLandmarks || !lastAnalysis) return;
  const a = lastAnalysis;
  const P = a.landmarksPx;
  const unit = Math.max(oc.width, oc.height) / 600;

  // 关键点
  ctx.fillStyle = "rgba(34, 211, 238, 0.85)";
  const rad = Math.max(1, 1.3 * unit);
  for (const p of P) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, rad, 0, Math.PI * 2);
    ctx.fill();
  }
  // 面部轮廓描边
  if (mpModule && mpModule.FaceLandmarker && mpModule.DrawingUtils) {
    try {
      const du = new mpModule.DrawingUtils(ctx);
      const norm = P.map((p) => ({ x: p.x / oc.width, y: p.y / oc.height, z: 0 }));
      du.drawConnectors(norm, mpModule.FaceLandmarker.FACE_LANDMARKS_FACE_OVAL, { color: "rgba(255,255,255,0.75)", lineWidth: 1.6 * unit });
      du.drawConnectors(norm, mpModule.FaceLandmarker.FACE_LANDMARKS_LIPS, { color: "rgba(251,113,133,0.9)", lineWidth: 1.4 * unit });
      du.drawConnectors(norm, mpModule.FaceLandmarker.FACE_LANDMARKS_LEFT_EYE, { color: "rgba(255,255,255,0.9)", lineWidth: 1.4 * unit });
      du.drawConnectors(norm, mpModule.FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE, { color: "rgba(255,255,255,0.9)", lineWidth: 1.4 * unit });
    } catch (e) { /* 轮廓绘制失败不影响结果 */ }
  }

  const R = a.rotated;
  const top = R[IDX.foreheadTop], chin = R[IDX.chin];
  const ext = (chin.y - top.y) * 0.12;
  const yA = top.y - ext, yB = chin.y + ext;
  const lineW = Math.max(1.5, 2.2 * unit);

  // 对称中线
  ctx.save();
  ctx.strokeStyle = "rgba(244, 114, 182, 0.95)";
  ctx.lineWidth = lineW;
  ctx.setLineDash([8 * unit, 6 * unit]);
  const m1 = unrotate({ x: a.midX, y: yA }, a.center, a.roll);
  const m2 = unrotate({ x: a.midX, y: yB }, a.center, a.roll);
  ctx.beginPath(); ctx.moveTo(m1.x, m1.y); ctx.lineTo(m2.x, m2.y); ctx.stroke();

  // 三庭横线
  const faceL = Math.min(R[IDX.cheekL].x, R[IDX.cheekR].x), faceR = Math.max(R[IDX.cheekL].x, R[IDX.cheekR].x);
  const pad = (faceR - faceL) * 0.14;
  ctx.strokeStyle = "rgba(251, 191, 36, 0.95)";
  for (const y of [top.y, R[IDX.browMid].y, R[IDX.subnasale].y, chin.y]) {
    const p1 = unrotate({ x: faceL - pad, y }, a.center, a.roll);
    const p2 = unrotate({ x: faceR + pad, y }, a.center, a.roll);
    ctx.beginPath(); ctx.moveTo(p1.x, p1.y); ctx.lineTo(p2.x, p2.y); ctx.stroke();
  }

  // 五眼竖线
  ctx.strokeStyle = "rgba(52, 211, 153, 0.95)";
  const eyeTopY = Math.min(R[IDX.eyeL_top].y, R[IDX.eyeR_top].y) - (faceR - faceL) * 0.12;
  const eyeBotY = Math.max(R[IDX.eyeL_bot].y, R[IDX.eyeR_bot].y) + (faceR - faceL) * 0.12;
  const xs = [R[IDX.cheekL].x, R[IDX.cheekR].x, R[IDX.eyeL_out].x, R[IDX.eyeL_in].x, R[IDX.eyeR_in].x, R[IDX.eyeR_out].x];
  for (const x of xs) {
    const p1 = unrotate({ x, y: eyeTopY }, a.center, a.roll);
    const p2 = unrotate({ x, y: eyeBotY }, a.center, a.roll);
    ctx.beginPath(); ctx.moveTo(p1.x, p1.y); ctx.lineTo(p2.x, p2.y); ctx.stroke();
  }
  ctx.restore();
}

// ---------------------------------------------------------------- 界面切换
function show(section) {
  for (const s of [els.home, els.loading, els.error, els.result]) s.classList.add("hidden");
  section.classList.remove("hidden");
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function showError(title, text) {
  els.errorTitle.textContent = title;
  els.errorText.textContent = text;
  show(els.error);
}

function animateNumber(el, target, duration) {
  const start = performance.now();
  const tick = (now) => {
    const t = clamp((now - start) / duration, 0, 1);
    const eased = 1 - Math.pow(1 - t, 3);
    el.textContent = String(Math.round(target * eased));
    if (t < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

function renderResult(canvas, analysis) {
  lastCanvas = canvas;
  lastAnalysis = analysis;
  showLandmarks = false;
  els.btnToggle.setAttribute("aria-pressed", "false");
  els.toggleText.textContent = "显示人脸关键点";
  els.legend.classList.add("hidden");
  drawPhoto(canvas);
  drawOverlay();

  // 分数环
  const C = 2 * Math.PI * 86;
  els.ringFg.style.strokeDasharray = String(C);
  els.ringFg.style.strokeDashoffset = String(C);
  els.scoreNum.textContent = "0";
  requestAnimationFrame(() => {
    setTimeout(() => {
      els.ringFg.style.strokeDashoffset = String(C * (1 - analysis.overall / 100));
    }, 60);
  });
  animateNumber(els.scoreNum, analysis.overall, 1200);

  els.badge.textContent = badgeFor(analysis);
  els.comment.textContent = commentary(analysis);

  const notes = [];
  if (Math.abs(analysis.metrics.yaw) > 0.22) notes.push("照片有些侧脸，正对镜头拍摄能让对称度和比例测量更准确。");
  if (analysis.metrics.faceFrac < 0.18) notes.push("人脸在画面中偏小，靠近一点拍会更准确。");
  if (analysis.faceCount > 1) notes.push("检测到 " + analysis.faceCount + " 张人脸，已为画面中最大的一张评分。");
  if (notes.length) { els.poseNote.textContent = notes.join(" "); els.poseNote.classList.remove("hidden"); }
  else els.poseNote.classList.add("hidden");

  els.subs.innerHTML = "";
  const bars = [];
  for (const sub of analysis.subs) {
    const div = document.createElement("div");
    div.className = "sub";
    div.innerHTML =
      '<div class="sub-head"><span class="sub-name">' + sub.name + "<small>" + sub.en + "</small></span>" +
      '<span class="sub-val">' + sub.score + "</span></div>" +
      '<div class="bar"><span></span></div>' +
      '<p class="sub-desc"></p>';
    div.querySelector(".sub-desc").textContent = subDescription(sub, analysis.metrics);
    els.subs.appendChild(div);
    bars.push([div.querySelector(".bar span"), sub.score]);
  }
  setTimeout(() => { for (const [bar, score] of bars) bar.style.width = score + "%"; }, 80);
  show(els.result);
}

// ---------------------------------------------------------------- 主流程
let busy = false;
async function handleFile(file) {
  if (!file || busy) return;
  busy = true;
  show(els.loading);
  els.loadingText.textContent = "正在读取照片…";
  let canvas;
  try {
    canvas = await fileToCanvas(file);
  } catch (e) {
    busy = false;
    showError("照片无法读取", "这个文件好像不是支持的图片格式，请换一张 JPG / PNG 照片试试～");
    return;
  }
  const lp = els.loadingPreview;
  lp.width = canvas.width; lp.height = canvas.height;
  lp.getContext("2d").drawImage(canvas, 0, 0);

  let lm;
  try {
    if (!landmarkerPromise) els.loadingText.textContent = "首次使用，正在加载 AI 模型…";
    lm = await getLandmarker();
  } catch (e) {
    console.error(e);
    busy = false;
    showError("AI 模型加载失败", "请检查网络连接后重试。模型只需首次下载，之后会由浏览器缓存。");
    return;
  }

  els.loadingText.textContent = "正在分析 478 个人脸关键点…";
  await new Promise((r) => setTimeout(r, 30));
  let result;
  try {
    result = lm.detect(canvas);
  } catch (e) {
    console.warn("GPU 推理失败，尝试重建 CPU 模型", e);
    try {
      const { FaceLandmarker, FilesetResolver } = mpModule;
      const fileset = await FilesetResolver.forVisionTasks(MP_WASM);
      lm = await FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MP_MODEL, delegate: "CPU" },
        runningMode: "IMAGE", numFaces: 3, outputFaceBlendshapes: true,
      });
      landmarkerPromise = Promise.resolve(lm);
      result = lm.detect(canvas);
    } catch (e2) {
      console.error(e2);
      busy = false;
      showError("分析失败", "这台设备暂时无法完成分析，请刷新页面后再试一次。");
      return;
    }
  }
  busy = false;
  if (!result || !result.faceLandmarks || result.faceLandmarks.length === 0) {
    showError("没有检测到人脸", "请换一张更清晰的正面照片：光线充足、面部完整、不要遮挡眼睛和嘴巴，再试一次吧～");
    return;
  }
  try {
    const analysis = analyze(canvas, result);
    window.__lastAnalysis = analysis; // 便于调试
    renderResult(canvas, analysis);
  } catch (e) {
    console.error(e);
    showError("分析失败", "这张照片的人脸关键点不太完整，请换一张清晰的正面照片再试试～");
  }
}

function bindInput(input) {
  input.addEventListener("change", () => {
    const f = input.files && input.files[0];
    input.value = "";
    if (f) handleFile(f);
  });
}
bindInput(els.inputCamera);
bindInput(els.inputAlbum);
els.btnCamera.addEventListener("click", () => els.inputCamera.click());
els.btnRetryCamera.addEventListener("click", () => els.inputCamera.click());
els.btnAlbum.addEventListener("click", () => els.inputAlbum.click());
els.btnRetryAlbum.addEventListener("click", () => els.inputAlbum.click());

els.btnToggle.addEventListener("click", () => {
  showLandmarks = !showLandmarks;
  els.btnToggle.setAttribute("aria-pressed", String(showLandmarks));
  els.toggleText.textContent = showLandmarks ? "隐藏人脸关键点" : "显示人脸关键点";
  els.legend.classList.toggle("hidden", !showLandmarks);
  drawOverlay();
});

els.btnAgain.addEventListener("click", () => {
  lastAnalysis = null;
  show(els.home);
});

// 暴露给自动化测试
window.__faceScore = { handleFile, analyze };

// 颜值打分 v2 · 100% 本地运行
// 1) Google MediaPipe Face Landmarker：478 个 3D 关键点 + 头部姿态矩阵 + blendshapes
// 2) SCUT-FBP5500 ResNet-18 颜值回归模型（FP16 ONNX，托管在本站 models/），通过 onnxruntime-web 在浏览器中推理
// 3) MiVOLO v2 年龄估计模型（4-bit 权重 + FP16，ONNX，托管在本站 models/），同样通过 onnxruntime-web 本地推理
// v4：支持多人合照（最多 6 张人脸），每张脸独立评分、预测年龄并给出详细分析

const MP_VERSION = "1.5.0";
const MP_ESM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@" + MP_VERSION + "/vision_bundle.mjs";
const MP_WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@" + MP_VERSION + "/wasm";
const MP_MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const ORT_VERSION = "1.31.1";
const ORT_ESM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@" + ORT_VERSION + "/dist/ort.wasm.min.mjs";
const ORT_DIST = "https://cdn.jsdelivr.net/npm/onnxruntime-web@" + ORT_VERSION + "/dist/";
const BEAUTY_MODEL = "models/scut_resnet18_beauty_fp16.onnx";
const AGE_MODEL = "models/mivolo_v2_age_q4f16.onnx";
const MAX_SIDE = 1024;
const MAX_FACES = 6;
const FACE_COLORS = ["#6366f1", "#ec4899", "#0ea5e9", "#f59e0b", "#10b981", "#8b5cf6"];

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
  cropCanvas: $("cropCanvas"), aiRaw: $("aiRaw"),
  ageCard: $("ageCard"), ageNum: $("ageNum"), ageRange: $("ageRange"), ageTag: $("ageTag"),
  groupSummary: $("groupSummary"), groupCount: $("groupCount"), peopleList: $("peopleList"),
  detailHeader: $("detailHeader"), detailBadge: $("detailBadge"), detailTitle: $("detailTitle"),
  photoHint: $("photoHint"),
};

// ---------------------------------------------------------------- 模型加载
let mpModule = null;
let landmarkerPromise = null;
let ort = null;
let beautyPromise = null;
let agePromise = null;

function setModelStatus(state, text) {
  els.modelStatus.classList.remove("ready", "loading", "error");
  if (state) els.modelStatus.classList.add(state);
  els.modelStatusText.textContent = text;
}

async function createLandmarker() {
  if (!mpModule) mpModule = await import(/* @vite-ignore */ MP_ESM);
  const { FaceLandmarker, FilesetResolver } = mpModule;
  const fileset = await FilesetResolver.forVisionTasks(MP_WASM);
  const opts = (delegate) => ({
    baseOptions: { modelAssetPath: MP_MODEL, delegate },
    runningMode: "IMAGE",
    numFaces: MAX_FACES,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true,
    minFaceDetectionConfidence: 0.35,
  });
  try {
    return await FaceLandmarker.createFromOptions(fileset, opts("GPU"));
  } catch (e) {
    console.warn("GPU delegate 不可用，改用 CPU", e);
    return await FaceLandmarker.createFromOptions(fileset, opts("CPU"));
  }
}

async function loadOrt() {
  if (!ort) ort = await import(/* @vite-ignore */ ORT_ESM);
  ort.env.wasm.wasmPaths = ORT_DIST;
  // GitHub Pages 无法设置 COOP/COEP，使用单线程 WASM，兼容所有手机浏览器
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  return ort;
}

async function createOnnxSession(url, label) {
  await loadOrt();
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(label + " model HTTP " + resp.status);
  const buf = await resp.arrayBuffer();
  return await ort.InferenceSession.create(buf, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
}

async function createBeautySession() {
  return await createOnnxSession(BEAUTY_MODEL, "beauty");
}

async function createAgeSession() {
  return await createOnnxSession(AGE_MODEL, "age");
}

function getLandmarker() {
  if (!landmarkerPromise) {
    landmarkerPromise = createLandmarker().catch((e) => { landmarkerPromise = null; throw e; });
  }
  return landmarkerPromise;
}
function getBeautySession() {
  if (!beautyPromise) {
    beautyPromise = createBeautySession().catch((e) => { beautyPromise = null; throw e; });
  }
  return beautyPromise;
}
function getAgeSession() {
  if (!agePromise) {
    agePromise = createAgeSession().catch((e) => { agePromise = null; throw e; });
  }
  return agePromise;
}

let modelsReady = false;
async function loadAllModels(onProgress) {
  setModelStatus("loading", "正在加载 AI 模型（首次约需几秒）…");
  try {
    if (onProgress) onProgress("正在加载人脸关键点模型…");
    const lm = await getLandmarker();
    if (onProgress) onProgress("正在加载 SCUT-FBP5500 颜值神经网络…");
    const session = await getBeautySession();
    if (onProgress) onProgress("正在加载 MiVOLO 年龄预测模型…");
    // 年龄模型加载失败不影响颜值评分
    let ageSession = null;
    try {
      ageSession = await getAgeSession();
    } catch (e) {
      console.warn("年龄模型加载失败，仅显示颜值评分", e);
    }
    modelsReady = true;
    setModelStatus("ready", ageSession ? "AI 模型已就绪 · 颜值 + 年龄 · 全部本地分析" : "颜值模型已就绪 · 年龄模型暂不可用");
    return { lm, session, ageSession };
  } catch (e) {
    setModelStatus("error", "AI 模型加载失败，请检查网络后重试");
    throw e;
  }
}

if ("requestIdleCallback" in window) {
  requestIdleCallback(() => loadAllModels().catch(() => {}), { timeout: 3000 });
} else {
  setTimeout(() => loadAllModels().catch(() => {}), 1200);
}

// ---------------------------------------------------------------- 图片读取（EXIF 方向 + 限制尺寸）
async function fileToCanvas(file) {
  let source = null;
  let revoke = null;
  if (typeof createImageBitmap === "function") {
    try {
      source = await createImageBitmap(file, { imageOrientation: "from-image" });
    } catch (e1) {
      try { source = await createImageBitmap(file); } catch (e2) { source = null; }
    }
  }
  if (!source) {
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

// ---------------------------------------------------------------- 工具
const dist3 = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, (a.z || 0) - (b.z || 0));
const dist2 = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const gauss = (value, ideal, sigma) => Math.exp(-0.5 * Math.pow((value - ideal) / sigma, 2));
const median = (arr) => { const s = [...arr].sort((a, b) => a - b); return s[Math.floor(s.length / 2)]; };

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

// 皮肤区域多边形（MediaPipe 关键点索引）
const SKIN_REGIONS = {
  forehead: [109, 10, 338, 337, 336, 285, 8, 55, 107, 108],
  cheekL: [50, 101, 118, 117, 123, 147, 187, 205, 36],
  cheekR: [280, 330, 347, 346, 352, 376, 411, 425, 266],
};

// ---------------------------------------------------------------- 姿态矩阵
// MediaPipe 的 4x4 变换矩阵把标准人脸模型变换到相机坐标；列主序存储。
function readMatrix(m) {
  const d = m.data || m;
  const R = [
    [d[0], d[4], d[8]],
    [d[1], d[5], d[9]],
    [d[2], d[6], d[10]],
  ];
  return R;
}

function poseAngles(R) {
  // R = Rz(roll) · Ry(yaw) · Rx(pitch)
  const yaw = Math.asin(clamp(-R[2][0], -1, 1));
  const pitch = Math.atan2(R[2][1], R[2][2]);
  const roll = Math.atan2(R[1][0], R[0][0]);
  const deg = 180 / Math.PI;
  return { yaw: yaw * deg, pitch: pitch * deg, roll: roll * deg };
}

// 把 3D 关键点反旋转回正面姿态坐标系
function poseNormalize(P, R) {
  const c = P.reduce((s, p) => ({ x: s.x + p.x, y: s.y + p.y, z: s.z + p.z }), { x: 0, y: 0, z: 0 });
  c.x /= P.length; c.y /= P.length; c.z /= P.length;
  return P.map((p) => {
    const v = [p.x - c.x, p.y - c.y, p.z - c.z];
    // C = R · v（在 SCUT 测试集上验证：该方向能抵消头部旋转，且与人工评分相关性最高）
    return {
      x: R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2],
      y: R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2],
      z: R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2],
    };
  });
}

// ---------------------------------------------------------------- 对齐裁剪（与 SCUT-FBP5500 取景一致）
const BOX = { bw: 0.559, bh: 0.647, bcx: 0.505, bcy: 0.566 };

function alignedCrop(canvas, P, rollDeg) {
  const W = canvas.width, H = canvas.height;
  const rot = document.createElement("canvas");
  rot.width = W; rot.height = H;
  const rctx = rot.getContext("2d");
  rctx.fillStyle = "#ffffff";
  rctx.fillRect(0, 0, W, H);
  rctx.imageSmoothingQuality = "high";
  const a = (rollDeg * Math.PI) / 180; // 画布 rotate 方向与 PIL rotate(-roll) 一致
  const cx = W / 2, cy = H / 2;
  rctx.translate(cx, cy);
  rctx.rotate(a);
  rctx.translate(-cx, -cy);
  rctx.drawImage(canvas, 0, 0);

  // 同样的旋转作用在关键点上
  const Q = P.map((p) => {
    const x = p.x - cx, y = p.y - cy;
    return { x: cx + Math.cos(a) * x - Math.sin(a) * y, y: cy + Math.sin(a) * x + Math.cos(a) * y };
  });
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  for (const q of Q) { xmin = Math.min(xmin, q.x); xmax = Math.max(xmax, q.x); ymin = Math.min(ymin, q.y); ymax = Math.max(ymax, q.y); }
  const fw = xmax - xmin, fh = ymax - ymin;
  const side = (fw / BOX.bw + fh / BOX.bh) / 2;
  const fcx = (xmin + xmax) / 2, fcy = (ymin + ymax) / 2;
  const left = fcx - BOX.bcx * side, top = fcy - BOX.bcy * side;

  // 对应训练预处理：缩放到 256×256 后中心裁剪 224×224
  const sq = document.createElement("canvas");
  sq.width = 256; sq.height = 256;
  const sctx = sq.getContext("2d");
  sctx.fillStyle = "#ffffff";
  sctx.fillRect(0, 0, 256, 256);
  sctx.imageSmoothingEnabled = true;
  sctx.imageSmoothingQuality = "high";
  sctx.drawImage(rot, left, top, side, side, 0, 0, 256, 256);
  const out = document.createElement("canvas");
  out.width = 224; out.height = 224;
  const octx = out.getContext("2d", { willReadFrequently: true });
  octx.drawImage(sq, 16, 16, 224, 224, 0, 0, 224, 224);
  rot.width = 0; rot.height = 0; sq.width = 0; sq.height = 0;
  return out;
}

const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];

function toTensorData(crop, mirror) {
  const d = crop.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, 224, 224).data;
  const out = new Float32Array(3 * 224 * 224);
  const plane = 224 * 224;
  for (let y = 0; y < 224; y++) {
    for (let x = 0; x < 224; x++) {
      const sx = mirror ? 223 - x : x;
      const i = (y * 224 + sx) * 4;
      const o = y * 224 + x;
      for (let c = 0; c < 3; c++) out[c * plane + o] = (d[i + c] / 255 - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
    }
  }
  return out;
}

async function runBeautyModel(session, crop) {
  const scores = [];
  for (const mirror of [false, true]) {
    const t = new ort.Tensor("float32", toTensorData(crop, mirror), [1, 3, 224, 224]);
    const res = await session.run({ input: t });
    scores.push(res.score.data[0]);
  }
  return { raw: (scores[0] + scores[1]) / 2, single: scores[0], mirror: scores[1] };
}

// ---------------------------------------------------------------- 年龄预测（MiVOLO v2）
// 预处理与 MiVOLO 官方一致：人脸框裁剪 → 按比例缩放并居中黑边填充到 384×384（letterbox）→ RGB → /255
// → ImageNet 均值/方差归一化。模型输入 [1, 6, 384, 384] = 人脸 3 通道 + 身体 3 通道；
// 单张自拍没有单独的身体框，按官方做法用“无身体”输入：全黑图像归一化后的值。
const AGE_SIZE = 384;
const AGE_TOP_EXTEND = 0.15; // 人脸检测框通常比关键点最高点（额头）再高约 15% 脸高，这里补齐

function ageFaceBox(P) {
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  for (const p of P) { xmin = Math.min(xmin, p.x); xmax = Math.max(xmax, p.x); ymin = Math.min(ymin, p.y); ymax = Math.max(ymax, p.y); }
  const lh = ymax - ymin;
  return { x0: xmin, y0: ymin - AGE_TOP_EXTEND * lh, x1: xmax, y1: ymax };
}

function ageLetterboxTensor(canvas, box) {
  // 裁剪人脸框；超出图片范围的部分填黑
  const x0 = Math.round(box.x0), y0 = Math.round(box.y0);
  const cw = Math.max(1, Math.round(box.x1) - x0), ch = Math.max(1, Math.round(box.y1) - y0);
  const crop = document.createElement("canvas");
  crop.width = cw; crop.height = ch;
  const cctx = crop.getContext("2d");
  cctx.fillStyle = "#000000";
  cctx.fillRect(0, 0, cw, ch);
  cctx.drawImage(canvas, -x0, -y0);

  const S = AGE_SIZE;
  const r = Math.min(S / ch, S / cw);
  const nw = Math.round(cw * r), nh = Math.round(ch * r);
  const dw = (S - nw) / 2, dh = (S - nh) / 2;
  const left = Math.round(dw - 0.1), top = Math.round(dh - 0.1);
  const lb = document.createElement("canvas");
  lb.width = S; lb.height = S;
  const lctx = lb.getContext("2d", { willReadFrequently: true });
  lctx.fillStyle = "#000000";
  lctx.fillRect(0, 0, S, S);
  lctx.imageSmoothingEnabled = true;
  lctx.imageSmoothingQuality = "high";
  lctx.drawImage(crop, 0, 0, cw, ch, left, top, nw, nh);

  const d = lctx.getImageData(0, 0, S, S).data;
  const plane = S * S;
  const out = new Float32Array(6 * plane);
  for (let c = 0; c < 3; c++) {
    const blackNorm = (0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
    out.fill(blackNorm, (3 + c) * plane, (4 + c) * plane);
  }
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) out[c * plane + i] = (d[i * 4 + c] / 255 - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
  }
  crop.width = 0; crop.height = 0; lb.width = 0; lb.height = 0;
  return out;
}

async function runAgeModel(ageSession, canvas, P) {
  const box = ageFaceBox(P);
  const data = ageLetterboxTensor(canvas, box);
  const t = new ort.Tensor("float32", data, [1, 6, AGE_SIZE, AGE_SIZE]);
  const res = await ageSession.run({ faces_bodies: t });
  const raw = Number(res.age.data[0]);
  if (!Number.isFinite(raw)) throw new Error("age NaN");
  return { raw, age: Math.round(clamp(raw, 1, 100)), box };
}

function ageTagFor(age) {
  if (age < 13) return "朝气蓬勃的小朋友 🧒";
  if (age < 18) return "青春少年感 🌱";
  if (age < 26) return "活力满满的青年 ✨";
  if (age < 36) return "自信从容的轻熟风 🌟";
  if (age < 50) return "成熟稳重有魅力 🍷";
  if (age < 65) return "优雅知性气质 🍂";
  return "岁月沉淀的智慧 🍵";
}

// ---------------------------------------------------------------- 皮肤区域分析
function pointInPoly(x, y, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i].x, yi = poly[i].y, xj = poly[j].x, yj = poly[j].y;
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

function skinAnalysis(canvas, P) {
  const W = canvas.width, H = canvas.height;
  let img;
  try { img = canvas.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, W, H); }
  catch (e) { return null; }
  const data = img.data;
  const regionStats = {};
  for (const [name, ids] of Object.entries(SKIN_REGIONS)) {
    const poly = ids.map((i) => P[i]);
    let minX = W, maxX = 0, minY = H, maxY = 0;
    for (const p of poly) { minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x); minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y); }
    minX = Math.max(0, Math.floor(minX)); maxX = Math.min(W - 1, Math.ceil(maxX));
    minY = Math.max(0, Math.floor(minY)); maxY = Math.min(H - 1, Math.ceil(maxY));
    const lum = [], rs = [], gs = [], bs = [];
    const mask = new Uint8Array(W * H);
    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        if (!pointInPoly(x + 0.5, y + 0.5, poly)) continue;
        const i = (y * W + x) * 4;
        const r = data[i], g = data[i + 1], b = data[i + 2];
        const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        // 排除明显非皮肤像素（过暗的阴影/头发、过曝）
        if (l < 25 || l > 250) continue;
        mask[y * W + x] = 1;
        lum.push(l); rs.push(r); gs.push(g); bs.push(b);
      }
    }
    if (lum.length < 20) { regionStats[name] = null; continue; }
    const meanL = lum.reduce((s, v) => s + v, 0) / lum.length;
    // 平滑度：相邻像素亮度差的平均绝对偏差（越大纹理/瑕疵越明显），用亮度归一
    let diffSum = 0, diffN = 0;
    for (let y = minY; y < maxY; y++) {
      for (let x = minX; x < maxX; x++) {
        const k = y * W + x;
        if (!mask[k]) continue;
        const l0 = 0.2126 * data[k * 4] + 0.7152 * data[k * 4 + 1] + 0.0722 * data[k * 4 + 2];
        if (mask[k + 1]) { const l1 = 0.2126 * data[(k + 1) * 4] + 0.7152 * data[(k + 1) * 4 + 1] + 0.0722 * data[(k + 1) * 4 + 2]; diffSum += Math.abs(l1 - l0); diffN++; }
        if (mask[k + W]) { const l1 = 0.2126 * data[(k + W) * 4] + 0.7152 * data[(k + W) * 4 + 1] + 0.0722 * data[(k + W) * 4 + 2]; diffSum += Math.abs(l1 - l0); diffN++; }
      }
    }
    const sorted = [...lum].sort((a, b) => a - b);
    const p10 = sorted[Math.floor(sorted.length * 0.1)], p90 = sorted[Math.floor(sorted.length * 0.9)];
    const meanR = rs.reduce((s, v) => s + v, 0) / rs.length;
    const meanB = bs.reduce((s, v) => s + v, 0) / bs.length;
    regionStats[name] = {
      n: lum.length, meanL, spread: p90 - p10,
      texture: diffN ? (diffSum / diffN) / Math.max(meanL, 1) * 100 : 0,
      warmth: (meanR - meanB) / Math.max(meanR + meanB, 1),
    };
  }
  const valid = Object.values(regionStats).filter(Boolean);
  if (!valid.length) return null;
  const avg = (k) => valid.reduce((s, r) => s + r[k], 0) / valid.length;
  const cheeks = [regionStats.cheekL, regionStats.cheekR].filter(Boolean);
  const sideDiff = cheeks.length === 2 ? Math.abs(cheeks[0].meanL - cheeks[1].meanL) / Math.max((cheeks[0].meanL + cheeks[1].meanL) / 2, 1) : 0.1;
  return {
    brightness: avg("meanL") / 255,
    evenness: avg("spread") / 255,   // 肤色均匀度：越小越均匀
    texture: avg("texture"),         // 局部纹理：越小越细腻
    warmth: avg("warmth"),
    sideDiff,                        // 左右脸光照差异
    regions: regionStats,
  };
}

// ---------------------------------------------------------------- 评分
function analyzeGeometry(canvas, result, faceIdx) {
  const W = canvas.width, H = canvas.height;
  const raw = result.faceLandmarks[faceIdx];
  const P = raw.map((p) => ({ x: p.x * W, y: p.y * H, z: (p.z || 0) * W }));
  const mats = result.facialTransformationMatrixes;
  let R;
  if (mats && mats[faceIdx]) {
    R = readMatrix(mats[faceIdx]);
  } else {
    R = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  }
  const pose = poseAngles(R);
  // 姿态归一化后的 3D 关键点（抵消 yaw / pitch / roll）
  const N = poseNormalize(P, R);
  const n = (k) => N[IDX[k]];

  // 中线
  const axisKeys = ["foreheadTop", "browMid", "noseBridgeTop", "noseTip", "subnasale", "lipTop", "chin"];
  const midX = median(axisKeys.map((k) => n(k).x));
  const faceW = Math.abs(n("cheekR").x - n("cheekL").x);
  const faceH = Math.abs(n("chin").y - n("foreheadTop").y);

  // 1. 3D 对称度
  const pairs = [
    ["eyeL_out", "eyeR_out"], ["eyeL_in", "eyeR_in"], ["eyeL_top", "eyeR_top"], ["eyeL_bot", "eyeR_bot"],
    ["browL_mid", "browR_mid"], ["browL_out", "browR_out"], ["browL_in", "browR_in"],
    ["cheekL", "cheekR"], ["templeL", "templeR"], ["noseL", "noseR"],
    ["mouthL", "mouthR"], ["jawL", "jawR"], ["jawL2", "jawR2"], ["jawL3", "jawR3"],
  ];
  if (N.length > 473) pairs.push(["irisL", "irisR"]);
  let asymSum = 0;
  for (const [a, b] of pairs) {
    const dl = Math.abs(n(a).x - midX), dr = Math.abs(n(b).x - midX);
    const horiz = Math.abs(dl - dr) / ((dl + dr) / 2 + 1e-6);
    const vert = Math.abs(n(a).y - n(b).y) / (faceH + 1e-6);
    const depth = Math.abs(n(a).z - n(b).z) / (faceW + 1e-6);
    asymSum += horiz * 0.5 + vert * 1.8 + depth * 0.6;
  }
  const asym = asymSum / pairs.length;
  const symQ = Math.exp(-asym / 0.15);

  // 2. 三庭
  const upper = Math.abs(n("browMid").y - n("foreheadTop").y);
  const middle = Math.abs(n("subnasale").y - n("browMid").y);
  const lower = Math.abs(n("chin").y - n("subnasale").y);
  const ts = upper + middle + lower + 1e-6;
  const thirds = [upper / ts, middle / ts, lower / ts];
  const idealThirds = [0.205, 0.385, 0.41];
  const thirdsDev = Math.sqrt(thirds.reduce((s, v, i) => s + Math.pow(v - idealThirds[i], 2), 0) / 3);
  const thirdsQ = Math.exp(-thirdsDev / 0.06);

  // 3. 五眼
  const leftSide = n("cheekL").x < n("cheekR").x;
  const outerL = leftSide ? n("cheekL") : n("cheekR");
  const outerR = leftSide ? n("cheekR") : n("cheekL");
  const eLo = leftSide ? n("eyeL_out") : n("eyeR_out");
  const eLi = leftSide ? n("eyeL_in") : n("eyeR_in");
  const eRi = leftSide ? n("eyeR_in") : n("eyeL_in");
  const eRo = leftSide ? n("eyeR_out") : n("eyeL_out");
  const seg = [Math.abs(eLo.x - outerL.x), Math.abs(eLi.x - eLo.x), Math.abs(eRi.x - eLi.x), Math.abs(eRo.x - eRi.x), Math.abs(outerR.x - eRo.x)];
  const eyeW = (seg[1] + seg[3]) / 2 + 1e-6;
  const fifths = seg.map((s) => s / eyeW);
  const fifthsDev =
    Math.abs(fifths[2] - 1.0) * 0.9 + Math.abs(fifths[1] - fifths[3]) * 0.8 +
    Math.abs((fifths[0] + fifths[4]) / 2 - 0.9) * 0.5 + Math.abs(fifths[0] - fifths[4]) * 0.5;
  const fifthsQ = Math.exp(-fifthsDev / 0.55);
  const propQ = Math.sqrt(thirdsQ * fifthsQ);

  // 4. 五官 / 下颌协调（并入对称维度的辅助参考）
  const eyeRatio = (dist3(n("eyeL_out"), n("eyeL_in")) / (dist3(n("eyeL_top"), n("eyeL_bot")) + 1e-6) +
    dist3(n("eyeR_out"), n("eyeR_in")) / (dist3(n("eyeR_top"), n("eyeR_bot")) + 1e-6)) / 2;
  const jawToFace = dist3(n("jawL"), n("jawR")) / (faceW + 1e-6);
  const faceRatio = faceH / (faceW + 1e-6);

  // 5. 表情
  const bs = {};
  const blends = result.faceBlendshapes && result.faceBlendshapes[faceIdx];
  if (blends && blends.categories) for (const cat of blends.categories) bs[cat.categoryName] = cat.score;
  const smile = ((bs.mouthSmileLeft || 0) + (bs.mouthSmileRight || 0)) / 2;
  const blink = ((bs.eyeBlinkLeft || 0) + (bs.eyeBlinkRight || 0)) / 2;
  const frown = ((bs.mouthFrownLeft || 0) + (bs.mouthFrownRight || 0)) / 2 + 0.3 * ((bs.browDownLeft || 0) + (bs.browDownRight || 0));
  const smileAsym = Math.abs((bs.mouthSmileLeft || 0) - (bs.mouthSmileRight || 0));

  return {
    P, N, R, pose, midX,
    asym, symQ, thirds, thirdsQ, fifths, fifthsQ, propQ,
    eyeRatio, jawToFace, faceRatio,
    smile, blink, frown, smileAsym,
  };
}

// 把 0~1 的质量映射到 60~99
const qToScore = (q) => Math.round(clamp(62 + 37 * clamp(q, 0, 1), 60, 99));

// SCUT 模型输出（约 1.5~4.6，数据集 1~5 分）→ 展示分
function aiToScore(raw) {
  const t = clamp((raw - 1.75) / (4.45 - 1.75), 0, 1);
  // 轻微的 S 曲线，让中间段更有区分度
  const s = 0.5 - 0.5 * Math.cos(Math.PI * t);
  const mixed = 0.65 * t + 0.35 * s;
  return Math.round(clamp(64 + 34 * mixed, 62, 98));
}

function percentileText(raw) {
  // 基于 SCUT-FBP5500 测试集（2200 张）模型输出分布的近似百分位
  const table = [[1.94, 1], [2.23, 5], [2.37, 10], [2.57, 25], [2.78, 50], [3.43, 75], [3.95, 90], [4.11, 95], [4.3, 99]];
  if (raw <= table[0][0]) return 1;
  for (let i = 1; i < table.length; i++) {
    if (raw <= table[i][0]) {
      const [x0, p0] = table[i - 1], [x1, p1] = table[i];
      return Math.round(p0 + ((raw - x0) / (x1 - x0)) * (p1 - p0));
    }
  }
  return 99;
}

function skinQuality(skin) {
  if (!skin) return { q: 0.6, parts: null };
  const evenQ = Math.exp(-Math.max(0, skin.evenness - 0.06) / 0.16);
  const smoothQ = Math.exp(-Math.max(0, skin.texture - 1.2) / 3.0);
  const lightQ = gauss(skin.brightness, 0.62, 0.2);
  const uniformQ = Math.exp(-skin.sideDiff / 0.22);
  const warmQ = gauss(skin.warmth, 0.2, 0.14);
  const q = evenQ * 0.25 + smoothQ * 0.25 + lightQ * 0.2 + uniformQ * 0.18 + warmQ * 0.12;
  return { q, parts: { evenQ, smoothQ, lightQ, uniformQ, warmQ } };
}

function expressionQuality(g, skinInfo) {
  const smileQ = clamp(smileCurve(g.smile), 0, 1);
  const openQ = clamp(1 - g.blink / 0.6, 0, 1);
  const calmQ = clamp(1 - g.frown / 0.5, 0, 1);
  const glow = skinInfo.parts ? skinInfo.parts.lightQ : 0.7;
  return smileQ * 0.4 + openQ * 0.25 + calmQ * 0.15 + glow * 0.2;
}
function smileCurve(smile) {
  // 自然微笑最好，完全无表情略低
  return 0.45 + 0.55 * clamp(smile / 0.5, 0, 1);
}

const WEIGHTS = { ai: 0.55, sym: 0.13, prop: 0.12, skin: 0.12, expr: 0.08 };

function faceBoxNorm(lms) {
  let minX = 1, maxX = 0, minY = 1, maxY = 0;
  for (const p of lms) { minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x); minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y); }
  return { minX, maxX, minY, maxY, cx: (minX + maxX) / 2, cy: (minY + maxY) / 2, area: (maxX - minX) * (maxY - minY) };
}

// 返回按从左到右（人脸中心 X）排序的人脸索引
function facesLeftToRight(result) {
  return result.faceLandmarks
    .map((lms, i) => ({ i, box: faceBoxNorm(lms) }))
    .sort((a, b) => a.box.cx - b.box.cx)
    .map((o) => o.i);
}

// 人脸缩略图（用于多人列表）
function makeThumb(canvas, P, size) {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of P) { minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x); minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y); }
  const fw = maxX - minX, fh = maxY - minY;
  const side = Math.max(fw, fh) * 1.45;
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2 - fh * 0.05;
  const c = document.createElement("canvas");
  c.width = size; c.height = size;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#f1ecef";
  ctx.fillRect(0, 0, size, size);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(canvas, cx - side / 2, cy - side / 2, side, side, 0, 0, size, size);
  return c;
}

async function analyze(canvas, result, session, ageSession, faceIdx) {
  if (faceIdx == null) {
    // 未指定时取最大的一张脸
    faceIdx = 0;
    let bestArea = -1;
    result.faceLandmarks.forEach((lms, i) => {
      const area = faceBoxNorm(lms).area;
      if (area > bestArea) { bestArea = area; faceIdx = i; }
    });
  }

  const g = analyzeGeometry(canvas, result, faceIdx);
  const skin = skinAnalysis(canvas, g.P);
  const skinInfo = skinQuality(skin);

  const t0 = performance.now();
  const crop = alignedCrop(canvas, g.P, g.pose.roll);
  const ai = await runBeautyModel(session, crop);
  const aiMs = performance.now() - t0;

  let age = null;
  const tAge = performance.now();
  if (ageSession) {
    try {
      age = await runAgeModel(ageSession, canvas, g.P);
    } catch (e) {
      console.warn("年龄预测失败", e);
      age = null;
    }
  }
  const ageMs = performance.now() - tAge;

  const aiScore = aiToScore(ai.raw);
  const symScore = qToScore(g.symQ);
  const propScore = qToScore(g.propQ);
  const skinScore = qToScore(skinInfo.q);
  const exprScore = qToScore(expressionQuality(g, skinInfo));

  let overall = WEIGHTS.ai * aiScore + WEIGHTS.sym * symScore + WEIGHTS.prop * propScore + WEIGHTS.skin * skinScore + WEIGHTS.expr * exprScore;
  const turned = Math.abs(g.pose.yaw) > 25 || Math.abs(g.pose.pitch) > 25;
  overall = Math.round(clamp(overall, 60, 99));

  const subs = [
    { key: "ai", name: "AI 综合审美", en: "SCUT-FBP5500 ResNet-18", score: aiScore, w: WEIGHTS.ai },
    { key: "sym", name: "3D 面部对称", en: "Pose-normalized Symmetry", score: symScore, w: WEIGHTS.sym },
    { key: "prop", name: "三庭五眼比例", en: "Facial Proportions", score: propScore, w: WEIGHTS.prop },
    { key: "skin", name: "肤质与光感", en: "Skin & Lighting", score: skinScore, w: WEIGHTS.skin },
    { key: "expr", name: "表情神态", en: "Expression", score: exprScore, w: WEIGHTS.expr },
  ];

  return {
    overall, subs, ai, aiScore, crop, aiMs, age, ageMs, turned,
    faceIdx, faceCount: result.faceLandmarks.length,
    box: faceBoxNorm(result.faceLandmarks[faceIdx]),
    metrics: {
      pose: g.pose, asym: g.asym, thirds: g.thirds, fifths: g.fifths, skin,
      smile: g.smile, blink: g.blink, eyeRatio: g.eyeRatio, jawToFace: g.jawToFace,
      percentile: percentileText(ai.raw),
    },
    landmarksPx: g.P, roll2d: g.pose.roll,
  };
}

// ---------------------------------------------------------------- 文案
function level(score) {
  if (score >= 92) return "非常出色";
  if (score >= 85) return "很棒";
  if (score >= 77) return "不错";
  return "自然耐看";
}

function subDescription(sub, m) {
  switch (sub.key) {
    case "ai":
      return "由在 SCUT-FBP5500（5500 张人脸、60 人评分）上训练的 ResNet-18 颜值回归模型给出，模型原始输出 " + m.aiRaw.toFixed(2) + " / 5，约相当于测试集中前 " + Math.max(1, 100 - m.percentile) + "% 的水平。";
    case "sym": {
      const a = (m.asym * 100).toFixed(1);
      if (sub.score >= 90) return "姿态校正后，左右眼、眉、嘴角与下颌的 3D 位置高度对称（偏差约 " + a + "%）。";
      if (sub.score >= 80) return "姿态校正后左右面部基本对称，细微差异让表情更生动（偏差约 " + a + "%）。";
      return "左右面部有一些自然差异，也可能受表情或遮挡影响（偏差约 " + a + "%）。";
    }
    case "prop": {
      const t = m.thirds.map((v) => v.toFixed(2)).join(" : ");
      const f = m.fifths[2].toFixed(2);
      if (sub.score >= 88) return "三庭（" + t + "）与五眼比例协调，两眼间距约为眼宽的 " + f + " 倍。";
      if (sub.score >= 78) return "三庭（" + t + "）与五眼比例整体均衡，两眼间距约为眼宽的 " + f + " 倍。";
      return "三庭（" + t + "）、两眼间距约为眼宽的 " + f + " 倍，比例有个人特色；刘海或角度也会影响测量。";
    }
    case "skin": {
      if (!m.skin) return "皮肤区域像素不足，按默认值估计。";
      const parts = [];
      parts.push(m.skin.evenness < 0.14 ? "脸颊与额头肤色均匀" : "肤色略有不均");
      parts.push(m.skin.texture < 2.6 ? "皮肤纹理细腻" : "皮肤纹理较明显");
      if (m.skin.sideDiff > 0.18) parts.push("左右脸光线不太均匀");
      else if (m.skin.brightness > 0.45 && m.skin.brightness < 0.85) parts.push("光线柔和");
      else if (m.skin.brightness <= 0.45) parts.push("光线偏暗");
      return "仅分析脸颊与额头皮肤区域：" + parts.join("，") + "。";
    }
    case "expr": {
      const parts = [];
      if (m.smile > 0.35) parts.push("笑容明亮有感染力");
      else if (m.smile > 0.12) parts.push("嘴角带着淡淡笑意");
      else parts.push("表情自然放松");
      parts.push(m.blink < 0.3 ? "眼神有神" : "眼睛略微眯起");
      return parts.join("，") + "。";
    }
  }
  return "";
}

function badgeFor(res) {
  const sorted = [...res.subs].sort((a, b) => b.score - a.score);
  const top = sorted[0].key;
  if (res.metrics.smile > 0.4) return "阳光亲和 ☀️";
  if (res.overall >= 92) return "氛围感天花板 ✨";
  if (top === "skin") return "清透好肤质 💧";
  if (top === "sym") return "精致骨相 💎";
  if (top === "prop") return "比例优越 📐";
  if (res.overall >= 80) return "清透耐看 🌸";
  return "气质独特 🌿";
}

function commentary(res) {
  const sorted = [...res.subs].sort((a, b) => b.score - a.score);
  const [t1, t2] = sorted;
  const m = res.metrics;
  const praise = {
    ai: "神经网络对整体面部美感的评价很高",
    sym: "3D 面部对称度出色，五官分布平衡",
    prop: "三庭五眼比例匀称协调",
    skin: "肤质细腻、光感清透",
    expr: "神态自然，表情很有感染力",
  };
  let s = "你最突出的是" + t1.name + "（" + t1.score + " 分）：" + praise[t1.key] + "；";
  s += t2.name + "同样" + level(t2.score) + "（" + t2.score + " 分）。";
  if (m.smile > 0.4) s += "灿烂的笑容让整张脸更有亲和力，很加分！";
  else if (m.smile > 0.12) s += "嘴角微微上扬，多了一份温柔的氛围感。";
  else s += "平静的神情显得从容耐看，试试微笑会更出彩哦。";
  if (res.overall >= 90) s += " 综合来看，这是一张很有高级感的照片。";
  else if (res.overall >= 80) s += " 综合来看，整体形象清爽耐看，很有辨识度。";
  else s += " 综合来看，你有自己独特的气质，自信就是最好的滤镜。";
  return s;
}

// ---------------------------------------------------------------- 绘制
let showLandmarks = false;
let lastAnalysis = null;

function drawPhoto(canvas) {
  const pc = els.photoCanvas;
  pc.width = canvas.width; pc.height = canvas.height;
  pc.getContext("2d").drawImage(canvas, 0, 0);
  els.overlayCanvas.width = canvas.width;
  els.overlayCanvas.height = canvas.height;
}

// 多人合照：给每张脸画彩色框 + 标签（#1 · 86分 · 24岁）
function drawFaceBoxes(ctx, oc) {
  const unit = Math.max(oc.width, oc.height) / 600;
  const fs = Math.max(13, Math.round(Math.min(oc.width, oc.height) / 22));
  const font = "700 " + fs + "px -apple-system, BlinkMacSystemFont, 'PingFang SC', sans-serif";
  // 1) 计算每个人脸框与标签位置
  const items = groupPeople.map((a, k) => {
    const b = a.box;
    const padX = (b.maxX - b.minX) * oc.width * 0.08;
    const padTop = (b.maxY - b.minY) * oc.height * 0.12;
    const padBot = (b.maxY - b.minY) * oc.height * 0.06;
    const x = b.minX * oc.width - padX, y = b.minY * oc.height - padTop;
    const w = (b.maxX - b.minX) * oc.width + padX * 2, h = (b.maxY - b.minY) * oc.height + padTop + padBot;
    const label = "#" + (k + 1) + " · " + a.overall + "分" + (a.age ? " · " + a.age.age + "岁" : "");
    ctx.save();
    ctx.font = font;
    const tw = ctx.measureText(label).width;
    ctx.restore();
    const pw = tw + fs * 0.9, ph = fs * 1.55;
    const lx = clamp(x + w / 2 - pw / 2, 2, Math.max(2, oc.width - pw - 2));
    let ly = y - ph - 3 * unit;
    if (ly < 2) ly = Math.min(oc.height - ph - 2, y + 3 * unit);
    return { a, k, x, y, w, h, label, pw, ph, lx, ly, selected: k === selectedIdx };
  });
  // 2) 标签互相重叠时，把靠右的标签向上（空间不够则向下）错开
  const overlaps = (p, q) => p.lx < q.lx + q.pw && q.lx < p.lx + p.pw && p.ly < q.ly + q.ph && q.ly < p.ly + p.ph;
  const gap = 3 * unit;
  for (let iter = 0; iter < 12; iter++) {
    let moved = false;
    for (let i = 0; i < items.length; i++) {
      for (let j = i + 1; j < items.length; j++) {
        const p = items[i], q = items[j];
        if (!overlaps(p, q)) continue;
        const up = Math.min(p.ly, q.ly) - q.ph - gap;
        if (up >= 2) q.ly = up;
        else q.ly = Math.min(oc.height - q.ph - 2, Math.max(p.ly, q.ly) + q.ph + gap);
        moved = true;
      }
    }
    if (!moved) break;
  }
  // 3) 画框
  for (const it of items) {
    const color = FACE_COLORS[it.k % FACE_COLORS.length];
    ctx.save();
    ctx.lineWidth = Math.max(2, (it.selected ? 4 : 2.4) * unit);
    ctx.strokeStyle = color;
    ctx.globalAlpha = it.selected ? 1 : 0.85;
    const r = Math.min(it.w, it.h) * 0.12;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(it.x, it.y, it.w, it.h, r); else ctx.rect(it.x, it.y, it.w, it.h);
    ctx.stroke();
    if (it.selected) {
      ctx.globalAlpha = 0.12;
      ctx.fillStyle = color;
      ctx.fill();
    }
    ctx.restore();
    it.a._hitBox = { x: it.x, y: it.y, w: it.w, h: it.h, lx: it.lx, ly: it.ly, pw: it.pw, ph: it.ph };
  }
  // 4) 画标签（选中的最后画，保证在最上层）
  const order = items.filter((it) => !it.selected).concat(items.filter((it) => it.selected));
  for (const it of order) {
    const color = FACE_COLORS[it.k % FACE_COLORS.length];
    ctx.save();
    ctx.font = font;
    ctx.fillStyle = color;
    ctx.globalAlpha = it.selected ? 1 : 0.92;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(it.lx, it.ly, it.pw, it.ph, it.ph / 2); else ctx.rect(it.lx, it.ly, it.pw, it.ph);
    ctx.fill();
    if (it.selected) { ctx.lineWidth = Math.max(1.5, 2 * unit); ctx.strokeStyle = "#ffffff"; ctx.stroke(); }
    ctx.globalAlpha = 1;
    ctx.fillStyle = "#ffffff";
    ctx.textBaseline = "middle";
    ctx.fillText(it.label, it.lx + fs * 0.45, it.ly + it.ph / 2 + fs * 0.05);
    ctx.restore();
  }
}

function drawOverlay() {
  const oc = els.overlayCanvas;
  const ctx = oc.getContext("2d");
  ctx.clearRect(0, 0, oc.width, oc.height);
  if (groupPeople.length > 1) drawFaceBoxes(ctx, oc);
  if (!showLandmarks || !lastAnalysis) return;
  const P = lastAnalysis.landmarksPx;
  const unit = Math.max(oc.width, oc.height) / 600;
  ctx.fillStyle = "rgba(34, 211, 238, 0.85)";
  const rad = Math.max(1, 1.3 * unit);
  for (const p of P) { ctx.beginPath(); ctx.arc(p.x, p.y, rad, 0, Math.PI * 2); ctx.fill(); }
  if (mpModule && mpModule.FaceLandmarker && mpModule.DrawingUtils) {
    try {
      const du = new mpModule.DrawingUtils(ctx);
      const norm = P.map((p) => ({ x: p.x / oc.width, y: p.y / oc.height, z: 0 }));
      const FL = mpModule.FaceLandmarker;
      du.drawConnectors(norm, FL.FACE_LANDMARKS_FACE_OVAL, { color: "rgba(255,255,255,0.75)", lineWidth: 1.6 * unit });
      du.drawConnectors(norm, FL.FACE_LANDMARKS_LIPS, { color: "rgba(251,113,133,0.9)", lineWidth: 1.4 * unit });
    } catch (e) { /* 忽略 */ }
  }
  // 皮肤分析区域
  ctx.save();
  ctx.strokeStyle = "rgba(52, 211, 153, 0.9)";
  ctx.lineWidth = Math.max(1.2, 1.6 * unit);
  ctx.setLineDash([5 * unit, 4 * unit]);
  for (const ids of Object.values(SKIN_REGIONS)) {
    ctx.beginPath();
    ids.forEach((id, i) => { const p = P[id]; if (i === 0) ctx.moveTo(p.x, p.y); else ctx.lineTo(p.x, p.y); });
    ctx.closePath();
    ctx.stroke();
  }
  ctx.restore();
  // 对称中线：连接额头与下巴的中轴点
  ctx.save();
  ctx.strokeStyle = "rgba(244, 114, 182, 0.95)";
  ctx.lineWidth = Math.max(1.5, 2.2 * unit);
  ctx.setLineDash([8 * unit, 6 * unit]);
  const top = P[IDX.foreheadTop], chin = P[IDX.chin];
  const dx = chin.x - top.x, dy = chin.y - top.y;
  ctx.beginPath();
  ctx.moveTo(top.x - dx * 0.12, top.y - dy * 0.12);
  ctx.lineTo(chin.x + dx * 0.08, chin.y + dy * 0.08);
  ctx.stroke();
  // 三庭线：经过眉间、鼻底，垂直于中轴
  const len = Math.hypot(dx, dy) || 1;
  const px = -dy / len, py = dx / len;
  const half = dist2(P[IDX.cheekL], P[IDX.cheekR]) * 0.62;
  ctx.strokeStyle = "rgba(251, 191, 36, 0.95)";
  for (const id of [IDX.foreheadTop, IDX.browMid, IDX.subnasale, IDX.chin]) {
    const p = P[id];
    ctx.beginPath();
    ctx.moveTo(p.x - px * half, p.y - py * half);
    ctx.lineTo(p.x + px * half, p.y + py * half);
    ctx.stroke();
  }
  ctx.restore();
}

// ---------------------------------------------------------------- 界面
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

// ---------------------------------------------------------------- 多人合照
let groupPeople = [];
let selectedIdx = 0;
let groupCanvas = null;

function renderGroup(canvas, people) {
  groupCanvas = canvas;
  groupPeople = people;
  const multi = people.length > 1;
  els.groupSummary.classList.toggle("hidden", !multi);
  els.detailHeader.classList.toggle("hidden", !multi);
  els.photoHint.classList.toggle("hidden", !multi);
  if (multi) {
    els.groupCount.textContent = "共检测到 " + people.length + " 人";
    els.peopleList.innerHTML = "";
    people.forEach((a, k) => {
      const color = FACE_COLORS[k % FACE_COLORS.length];
      const row = document.createElement("button");
      row.type = "button";
      row.className = "person-row";
      row.style.setProperty("--pc", color);
      row.setAttribute("data-idx", String(k));
      const thumb = makeThumb(canvas, a.landmarksPx, 112);
      thumb.className = "person-thumb";
      const num = document.createElement("span");
      num.className = "person-num";
      num.textContent = "#" + (k + 1);
      const info = document.createElement("span");
      info.className = "person-info";
      const stats = document.createElement("span");
      stats.className = "person-stats";
      stats.innerHTML = '<b class="person-score"></b><span class="person-age"></span>';
      stats.querySelector(".person-score").textContent = a.overall + " 分";
      stats.querySelector(".person-age").textContent = a.age ? "🎂 " + a.age.age + " 岁" : "年龄 —";
      const tag = document.createElement("span");
      tag.className = "person-tag";
      tag.textContent = badgeFor(a);
      info.appendChild(stats);
      info.appendChild(tag);
      const arrow = document.createElement("span");
      arrow.className = "person-arrow";
      arrow.textContent = "›";
      row.appendChild(num);
      row.appendChild(thumb);
      row.appendChild(info);
      row.appendChild(arrow);
      row.addEventListener("click", () => selectPerson(k, true));
      els.peopleList.appendChild(row);
    });
  } else {
    els.peopleList.innerHTML = "";
  }
  selectPerson(0, false);
  show(els.result);
}

function selectPerson(k, scrollToDetail) {
  if (!groupPeople[k]) return;
  selectedIdx = k;
  const multi = groupPeople.length > 1;
  const rows = els.peopleList.querySelectorAll(".person-row");
  rows.forEach((row, i) => {
    row.classList.toggle("active", i === k);
    row.setAttribute("aria-pressed", String(i === k));
  });
  if (multi) {
    const color = FACE_COLORS[k % FACE_COLORS.length];
    els.detailBadge.textContent = "#" + (k + 1);
    els.detailBadge.style.background = color;
    els.detailTitle.textContent = "#" + (k + 1) + " 号人物详细分析";
  }
  renderPerson(groupPeople[k]);
  drawOverlay();
  if (scrollToDetail && multi) {
    els.detailHeader.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

els.overlayCanvas.addEventListener("click", (ev) => {
  if (groupPeople.length < 2) return;
  const oc = els.overlayCanvas;
  const rect = oc.getBoundingClientRect();
  const x = (ev.clientX - rect.left) * (oc.width / rect.width);
  const y = (ev.clientY - rect.top) * (oc.height / rect.height);
  let hit = -1, bestD = Infinity;
  groupPeople.forEach((a, k) => {
    const b = a._hitBox;
    if (!b) return;
    const inBox = x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h;
    const inLabel = x >= b.lx && x <= b.lx + b.pw && y >= b.ly && y <= b.ly + b.ph;
    if (inBox || inLabel) {
      const d = Math.hypot(x - (b.x + b.w / 2), y - (b.y + b.h / 2));
      if (d < bestD) { bestD = d; hit = k; }
    }
  });
  if (hit >= 0) selectPerson(hit, false);
});

function renderPerson(a) {
  lastAnalysis = a;
  showLandmarks = false;
  els.btnToggle.setAttribute("aria-pressed", "false");
  els.toggleText.textContent = "显示人脸关键点";
  els.legend.classList.add("hidden");
  drawPhoto(groupCanvas);
  drawOverlay();

  const C = 2 * Math.PI * 86;
  els.ringFg.style.strokeDasharray = String(C);
  els.ringFg.style.strokeDashoffset = String(C);
  els.scoreNum.textContent = "0";
  setTimeout(() => { els.ringFg.style.strokeDashoffset = String(C * (1 - a.overall / 100)); }, 60);
  animateNumber(els.scoreNum, a.overall, 1200);

  els.badge.textContent = badgeFor(a);
  els.comment.textContent = commentary(a);

  const notes = [];
  const pose = a.metrics.pose;
  if (a.turned) notes.push("⚠️ 检测到头部偏转较大（左右 " + Math.abs(pose.yaw).toFixed(0) + "°，上下 " + Math.abs(pose.pitch).toFixed(0) + "°），分数可能不准确，建议正对镜头重新拍摄。");
  else if (Math.abs(pose.yaw) > 15) notes.push("头部略有侧转（约 " + Math.abs(pose.yaw).toFixed(0) + "°），已通过 3D 姿态校正，正对镜头会更准确。");
  els.poseNote.classList.toggle("warn", a.turned);
  if (notes.length) { els.poseNote.textContent = notes.join(" "); els.poseNote.classList.remove("hidden"); }
  else els.poseNote.classList.add("hidden");

  // AI 裁剪预览
  const cc = els.cropCanvas;
  cc.getContext("2d").drawImage(a.crop, 0, 0);
  els.aiRaw.textContent = "AI 模型原始评分：" + a.ai.raw.toFixed(2) + " / 5 → " + a.aiScore + " 分";

  // AI 预测年龄
  if (a.age) {
    const age = a.age.age;
    els.ageNum.textContent = String(age);
    const lo = Math.max(1, age - 4), hi = age + 4;
    els.ageRange.textContent = "参考范围 约 " + lo + "–" + hi + " 岁";
    els.ageTag.textContent = ageTagFor(age);
    els.ageCard.classList.remove("unavailable");
  } else {
    els.ageNum.textContent = "—";
    els.ageRange.textContent = "年龄模型暂不可用";
    els.ageTag.textContent = "不影响颜值评分";
    els.ageCard.classList.add("unavailable");
  }

  els.subs.innerHTML = "";
  const bars = [];
  const m = { ...a.metrics, aiRaw: a.ai.raw };
  for (const sub of a.subs) {
    const div = document.createElement("div");
    div.className = "sub";
    div.innerHTML =
      '<div class="sub-head"><span class="sub-name">' + sub.name + "<small>" + sub.en + '</small><span class="sub-weight">权重 ' + Math.round(sub.w * 100) + "%</span></span>" +
      '<span class="sub-val">' + sub.score + "</span></div>" +
      '<div class="bar"><span></span></div>' +
      '<p class="sub-desc"></p>' +
      '<p class="contrib">对综合分贡献约 ' + (sub.score * sub.w).toFixed(1) + " 分</p>";
    div.querySelector(".sub-desc").textContent = subDescription(sub, m);
    els.subs.appendChild(div);
    bars.push([div.querySelector(".bar span"), sub.score]);
  }
  setTimeout(() => { for (const [bar, score] of bars) bar.style.width = score + "%"; }, 80);
}

// ---------------------------------------------------------------- 主流程
let busy = false;
async function handleFile(file) {
  if (!file || busy) return;
  busy = true;
  const tStart = performance.now();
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

  let lm, session, ageSession;
  try {
    ({ lm, session, ageSession } = await loadAllModels((t) => { els.loadingText.textContent = t; }));
  } catch (e) {
    console.error(e);
    busy = false;
    showError("AI 模型加载失败", "请检查网络连接后重试。模型只需首次下载，之后会由浏览器缓存。");
    return;
  }

  els.loadingText.textContent = "正在定位 478 个人脸关键点…";
  await new Promise((r) => setTimeout(r, 20));
  let result;
  const tDet = performance.now();
  try {
    result = lm.detect(canvas);
  } catch (e) {
    console.warn("检测失败，尝试 CPU 模型", e);
    try {
      const { FaceLandmarker, FilesetResolver } = mpModule;
      const fileset = await FilesetResolver.forVisionTasks(MP_WASM);
      lm = await FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MP_MODEL, delegate: "CPU" },
        runningMode: "IMAGE", numFaces: MAX_FACES, minFaceDetectionConfidence: 0.35, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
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
  const detMs = performance.now() - tDet;
  if (!result || !result.faceLandmarks || result.faceLandmarks.length === 0) {
    busy = false;
    showError("没有检测到人脸", "请换一张更清晰的正面照片：光线充足、面部完整、不要遮挡眼睛和嘴巴，再试一次吧～");
    return;
  }
  try {
    const order = facesLeftToRight(result);
    const n = order.length;
    if (n > 1) els.loadingText.textContent = "检测到 " + n + " 张人脸，正在分析第 1 / " + n + " 张人脸…";
    else els.loadingText.textContent = "正在运行颜值神经网络、预测年龄并分析肤质…";
    await new Promise((r) => setTimeout(r, 20));
    const people = [];
    for (let k = 0; k < n; k++) {
      if (n > 1) {
        els.loadingText.textContent = "正在分析第 " + (k + 1) + " / " + n + " 张人脸…";
        await new Promise((r) => setTimeout(r, 20));
      }
      const a = await analyze(canvas, result, session, ageSession, order[k]);
      a.personNo = k + 1;
      people.push(a);
    }
    const timing = {
      detectMs: Math.round(detMs),
      aiMs: Math.round(people.reduce((s, a) => s + a.aiMs, 0)),
      ageMs: Math.round(people.reduce((s, a) => s + a.ageMs, 0)),
      totalMs: Math.round(performance.now() - tStart),
    };
    people.forEach((a) => { a.timing = timing; });
    window.__lastAnalysis = people[0];
    window.__lastPeople = people;
    renderGroup(canvas, people);
  } catch (e) {
    console.error(e);
    showError("分析失败", "这张照片暂时无法完成分析，请换一张清晰的正面照片再试试～");
  }
  busy = false;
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
  groupPeople = [];
  show(els.home);
});

window.__faceScore = { handleFile, analyze, modelsReady: () => modelsReady, selectPerson, people: () => groupPeople };

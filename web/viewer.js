"use strict";

// Thin browser bridge for blood-gltf-viewer (zero parsing, validation, IBL baking,
// animation, or skinning math in JS).
// All parsing, meshopt/KTX2 decompression, HDR IBL baking, animation/skinning/visibility,
// and the reference CPU software rasterizer run inside `gltf_web_viewer.wasm` with zero imports.

const glCanvas = document.getElementById("gl-canvas");
const cpuCanvas = document.getElementById("cpu-canvas");
const ctx = cpuCanvas.getContext("2d");
const badgeEl = document.getElementById("backend-badge");
const statsEl = document.getElementById("stats");
const errEl = document.getElementById("error");
const dropHint = document.getElementById("drop-hint");
const playBtn = document.getElementById("play-btn");
const modeBtn = document.getElementById("mode-btn");
const backendBtn = document.getElementById("backend-btn");
const clearIblBtn = document.getElementById("clear-ibl-btn");
const resetBtn = document.getElementById("reset-btn");
const resSel = document.getElementById("res-select");
const fileInput = document.getElementById("file-input");
const stage = document.getElementById("stage");

const ERR_CAP = 1024;
const DEFAULT_SCENE_CAP = 16 * 1024 * 1024;
const DEFAULT_IBL_CAP = 512 * 1024;
const MAX_IBL_PACKED_BYTES = 64 * 1024 * 1024;
const MAX_SINGLE_FILE_BYTES = 128 * 1024 * 1024;
const MAX_GPU_W = 1920;
const MAX_GPU_H = 1080;

let wasm = null;
let scenePtr = 0;
let sceneCap = 0;
let sceneLen = 0;
let iblPtr = 0;
let iblCap = 0;
let iblLen = 0;
let iblName = "";
let framePtr = 0;
let frameCap = 0;
let paramsPtr = 0;
let statsPtr = 0;
let camOutPtr = 0;
let errPtr = 0;

// Reusable WASM pose buffers for GPU backend (`viewer_eval_pose`)
let nodeMatsPtr = 0;
let nodeMatsCap = 0;
let visPtr = 0;
let visCap = 0;
let jointMatsPtr = 0;
let jointMatsCap = 0;
let morphOffPtr = 0;
let morphOffCap = 0;
let morphWPtr = 0;
let morphWCap = 0;
let poseNodeCount = 0;
let poseJointCount = 0;
let poseMorphCount = 0;
let poseHasMorphAnims = false;
let poseAnimCount = 0;
let poseReady = false;
let poseDirty = true;
let jointsDirty = true;

let cpuWidth = 480;
let cpuHeight = 360;
let lastCpuResValue = "480x360";
let imageData = ctx.createImageData(cpuWidth, cpuHeight);

let glBackend = null;
let useGpu = false;
let gpuSceneSynced = false;
let gpuIblSynced = false;

// Camera orbit state
let target = [0, 0, 0];
let yaw = 0.55;
let pitch = 0.25;
let dist = 3.0;
let znear = 0.01;
let zfar = 1000.0;
let baseDist = 3.0;
let baseTarget = [0, 0, 0];
const yfov = 0.7853981633974483;

let playing = true;
let unlit = false;
let animTime = 0;
let lastFrameMs = 0;
let dragging = false;
let lastX = 0;
let lastY = 0;
let hasScene = false;
let needsRender = false;
let hasRenderErr = false;
let iblEpoch = 0;
let sceneEpoch = 0;
let animDuration = 0;
let modelName = "";
let sceneTriCount = 0;
let sceneTexCount = 0;

function showError(msg, isRender = false) {
  if (!msg) {
    errEl.style.display = "none";
    errEl.textContent = "";
    hasRenderErr = false;
    return;
  }
  errEl.style.display = "block";
  errEl.textContent = msg;
  hasRenderErr = isRender;
}

function readUtf8(ptr, len) {
  const bytes = new Uint8Array(wasm.memory.buffer, ptr, len);
  let end = bytes.indexOf(0);
  if (end < 0) end = len;
  return new TextDecoder().decode(bytes.subarray(0, end)).trim();
}

function alloc(bytes) {
  const p = wasm.blood_alloc(bytes, 16) >>> 0;
  if (!p) throw new Error(`blood_alloc(${bytes}) failed`);
  return p;
}

function freeIfSet(ptr, cap) {
  if (ptr && cap) wasm.blood_free(ptr, cap);
}

function computeGpuSize() {
  const rect = glCanvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  let w = Math.max(1, Math.round((rect.width || 960) * dpr));
  let h = Math.max(1, Math.round((rect.height || 720) * dpr));
  if (w > MAX_GPU_W) {
    const s = MAX_GPU_W / w;
    w = MAX_GPU_W;
    h = Math.max(1, Math.round(h * s));
  }
  if (h > MAX_GPU_H) {
    const s = MAX_GPU_H / h;
    h = MAX_GPU_H;
    w = Math.max(1, Math.round(w * s));
  }
  return [w, h];
}

function syncBackendUi() {
  const gpuAvail = glBackend && !glBackend.isContextLost();
  if (useGpu && !gpuAvail) useGpu = false;
  glCanvas.hidden = !useGpu;
  cpuCanvas.hidden = useGpu;
  backendBtn.textContent = useGpu ? "GPU" : "CPU";
  backendBtn.classList.toggle("active", useGpu);
  backendBtn.disabled = !gpuAvail;
  backendBtn.title = gpuAvail
    ? "Toggle WebGL2 GPU vs Pure Blood CPU rasterizer"
    : "WebGL2 unavailable — using Pure Blood CPU rasterizer";
  badgeEl.textContent = useGpu
    ? "WebGL2 GPU · Pure Blood WASM · 0 imports"
    : "100% Pure Blood · WASM · 0 imports";
  if (useGpu) {
    if (resSel.value !== "auto") lastCpuResValue = resSel.value;
    resSel.value = "auto";
    resSel.disabled = true;
    resSel.title = "GPU uses native DPR resolution (switch to CPU to change software resolution)";
  } else {
    resSel.disabled = false;
    resSel.value = lastCpuResValue;
    resSel.title = "CPU software render resolution";
  }
}

function ensureFrameBuf(w, h) {
  const need = w * h * 4;
  if (need > frameCap) {
    const oldPtr = framePtr, oldCap = frameCap;
    framePtr = 0;
    frameCap = 0;
    freeIfSet(oldPtr, oldCap);
    framePtr = alloc(need);
    frameCap = need;
  }
  if (cpuCanvas.width !== w || cpuCanvas.height !== h) {
    cpuCanvas.width = w;
    cpuCanvas.height = h;
    imageData = ctx.createImageData(w, h);
  }
}

function ensurePoseBufs(nodeCount, jointCount, morphCount) {
  const nmNeed = Math.max(16, nodeCount * 16 * 4);
  if (nmNeed > nodeMatsCap) {
    const oldPtr = nodeMatsPtr, oldCap = nodeMatsCap;
    nodeMatsPtr = 0; nodeMatsCap = 0;
    freeIfSet(oldPtr, oldCap);
    nodeMatsPtr = alloc(nmNeed);
    nodeMatsCap = nmNeed;
  }
  const visNeed = Math.max(16, nodeCount);
  if (visNeed > visCap) {
    const oldPtr = visPtr, oldCap = visCap;
    visPtr = 0; visCap = 0;
    freeIfSet(oldPtr, oldCap);
    visPtr = alloc(visNeed);
    visCap = visNeed;
  }
  const jmNeed = Math.max(16, jointCount * 16 * 4);
  if (jmNeed > jointMatsCap) {
    const oldPtr = jointMatsPtr, oldCap = jointMatsCap;
    jointMatsPtr = 0; jointMatsCap = 0;
    freeIfSet(oldPtr, oldCap);
    jointMatsPtr = alloc(jmNeed);
    jointMatsCap = jmNeed;
  }
  if (morphCount > 0) {
    const moNeed = Math.max(16, (nodeCount + 1) * 4);
    if (moNeed > morphOffCap) {
      const oldPtr = morphOffPtr, oldCap = morphOffCap;
      morphOffPtr = 0; morphOffCap = 0;
      freeIfSet(oldPtr, oldCap);
      morphOffPtr = alloc(moNeed);
      morphOffCap = moNeed;
    }
    const mwNeed = Math.max(16, morphCount * 4);
    if (mwNeed > morphWCap) {
      const oldPtr = morphWPtr, oldCap = morphWCap;
      morphWPtr = 0; morphWCap = 0;
      freeIfSet(oldPtr, oldCap);
      morphWPtr = alloc(mwNeed);
      morphWCap = mwNeed;
    }
  }
  poseNodeCount = nodeCount;
  poseJointCount = jointCount;
  poseMorphCount = morphCount;
}

function writeBytes(src) {
  const p = alloc(src.byteLength || 16);
  new Uint8Array(wasm.memory.buffer, p, src.byteLength).set(src);
  return p;
}

function uploadSceneToGpuFromWasm() {
  if (!glBackend || glBackend.isContextLost() || sceneLen <= 0) {
    gpuSceneSynced = false;
    return true;
  }
  try {
    // Copy slice out of WASM memory only during upload (BSVN parser reads in place)
    const packedView = new Uint8Array(wasm.memory.buffer, scenePtr, sceneLen);
    const info = glBackend.uploadScene(packedView);
    ensurePoseBufs(info.nodeCount, info.totalJoints, info.hasMorphAnims ? info.totalMorphWeights : 0);
    poseHasMorphAnims = !!info.hasMorphAnims && info.totalMorphWeights > 0;
    poseAnimCount = info.animCount;
    poseReady = false;
    poseDirty = true;
    jointsDirty = true;
    gpuSceneSynced = true;
    return true;
  } catch (e) {
    glBackend.disposeScene();
    poseReady = false;
    poseNodeCount = 0;
    poseJointCount = 0;
    poseMorphCount = 0;
    poseHasMorphAnims = false;
    poseAnimCount = 0;
    gpuSceneSynced = false;
    showError(`WebGL2 scene upload failed (falling back to CPU): ${e.message || e}`);
    useGpu = false;
    syncBackendUi();
    return false;
  }
}

function uploadIblToGpuFromWasm() {
  if (!glBackend || glBackend.isContextLost() || iblLen <= 0) {
    gpuIblSynced = false;
    return true;
  }
  try {
    const biblView = new Uint8Array(wasm.memory.buffer, iblPtr, iblLen);
    glBackend.uploadIbl(biblView);
    gpuIblSynced = true;
    return true;
  } catch (e) {
    glBackend.disposeIbl();
    gpuIblSynced = false;
    showError(`WebGL2 IBL upload failed (falling back to CPU): ${e.message || e}`);
    useGpu = false;
    syncBackendUi();
    return false;
  }
}

function packAndLoad(fnName, inputBytes, label, clearErr = true) {
  if (clearErr) showError("");
  const t0 = performance.now();
  let inPtr = 0;
  let nextPtr = 0;
  let nextCap = 0;
  try {
    inPtr = writeBytes(inputBytes);
    nextCap = DEFAULT_SCENE_CAP;
    nextPtr = alloc(nextCap);
    new Uint8Array(wasm.memory.buffer, errPtr, ERR_CAP).fill(0);
    let rc = Number(wasm[fnName](inPtr, inputBytes.byteLength, nextPtr, nextCap, errPtr, ERR_CAP));
    if (rc < 0) {
      const need = -rc;
      if (need > 512 * 1024 * 1024) {
        showError(`${label}: packed scene too large (${(need / 1048576).toFixed(1)} MiB)`);
        return false;
      }
      freeIfSet(nextPtr, nextCap);
      nextPtr = 0;
      nextCap = 0;
      nextCap = need;
      nextPtr = alloc(nextCap);
      new Uint8Array(wasm.memory.buffer, errPtr, ERR_CAP).fill(0);
      rc = Number(wasm[fnName](inPtr, inputBytes.byteLength, nextPtr, nextCap, errPtr, ERR_CAP));
    }
    if (rc <= 0) {
      const msg = readUtf8(errPtr, ERR_CAP) || "Failed to load model";
      showError(`${label}: ${msg}`);
      return false;
    }
    const camRc = wasm.viewer_default_camera(nextPtr, rc, 0.55, 0.25, 2.3, yfov, camOutPtr, 11);
    if (camRc !== 0) {
      showError(`${label}: failed to compute default camera (${camRc})`);
      return false;
    }
    // Commit atomically so failed loads preserve the previously displayed scene
    const oldPtr = scenePtr, oldCap = sceneCap;
    scenePtr = nextPtr;
    sceneCap = nextCap;
    sceneLen = rc;
    nextPtr = 0;
    nextCap = 0;
    freeIfSet(oldPtr, oldCap);

    const cf = new Float32Array(wasm.memory.buffer, camOutPtr, 11);
    baseTarget = [cf[3], cf[4], cf[5]];
    target = [...baseTarget];
    const dx = cf[0] - cf[3], dy = cf[1] - cf[4], dz = cf[2] - cf[5];
    baseDist = Math.max(Math.hypot(dx, dy, dz), 0.1);
    dist = baseDist;
    yaw = Math.atan2(dx, dz);
    pitch = Math.asin(Math.max(-0.98, Math.min(0.98, dy / baseDist)));
    znear = cf[6];
    zfar = cf[7];
    sceneTriCount = Math.round(cf[8]);
    sceneTexCount = Math.round(cf[9]);
    animDuration = cf[10];
    animTime = 0;
    modelName = label;
    hasScene = true;
    poseReady = false;
    poseDirty = true;
    jointsDirty = true;
    gpuSceneSynced = false;
    if (glBackend && !glBackend.isContextLost()) {
      uploadSceneToGpuFromWasm();
    }
    needsRender = true;
    dropHint.classList.add("hidden");
    const loadMs = (performance.now() - t0).toFixed(1);
    statsEl.textContent = `${label} loaded in ${loadMs} ms · ${sceneTriCount} tris · ${sceneTexCount} tex`;
    return true;
  } catch (e) {
    showError(`${label}: ${e.message || e}`);
    return false;
  } finally {
    freeIfSet(nextPtr, nextCap);
    freeIfSet(inPtr, inputBytes.byteLength || 16);
  }
}

function loadHdrBytes(inputBytes, label) {
  showError("");
  const t0 = performance.now();
  let inPtr = 0;
  let nextPtr = 0;
  let nextCap = 0;
  try {
    inPtr = writeBytes(inputBytes);
    nextCap = DEFAULT_IBL_CAP;
    nextPtr = alloc(nextCap);
    new Uint8Array(wasm.memory.buffer, errPtr, ERR_CAP).fill(0);
    let rc = Number(wasm.viewer_bake_hdr(inPtr, inputBytes.byteLength, nextPtr, nextCap, errPtr, ERR_CAP));
    if (rc < 0) {
      const need = -rc;
      if (need > MAX_IBL_PACKED_BYTES) {
        showError(`${label}: baked IBL too large (${(need / 1048576).toFixed(1)} MiB)`);
        return false;
      }
      freeIfSet(nextPtr, nextCap);
      nextPtr = 0;
      nextCap = 0;
      nextCap = need;
      nextPtr = alloc(nextCap);
      new Uint8Array(wasm.memory.buffer, errPtr, ERR_CAP).fill(0);
      rc = Number(wasm.viewer_bake_hdr(inPtr, inputBytes.byteLength, nextPtr, nextCap, errPtr, ERR_CAP));
    }
    if (rc <= 0) {
      const msg = readUtf8(errPtr, ERR_CAP) || "Failed to bake HDR environment";
      showError(`${label}: ${msg}`);
      return false;
    }
    // Atomic swap so failed HDR loads preserve the active environment
    const oldPtr = iblPtr, oldCap = iblCap;
    iblPtr = nextPtr;
    iblCap = nextCap;
    iblLen = rc;
    iblName = label;
    nextPtr = 0;
    nextCap = 0;
    freeIfSet(oldPtr, oldCap);
    gpuIblSynced = false;
    if (glBackend && !glBackend.isContextLost()) {
      uploadIblToGpuFromWasm();
    }
    clearIblBtn.hidden = false;
    clearIblBtn.textContent = `Clear IBL (${label})`;
    needsRender = true;
    const ms = (performance.now() - t0).toFixed(1);
    if (!hasScene) {
      statsEl.textContent = `IBL ready: ${label} baked in ${ms} ms (${(rc / 1024).toFixed(0)} KB)`;
    }
    return true;
  } catch (e) {
    showError(`${label}: ${e.message || e}`);
    return false;
  } finally {
    freeIfSet(nextPtr, nextCap);
    freeIfSet(inPtr, inputBytes.byteLength || 16);
  }
}

async function handleFiles(fileList) {
  if (!wasm || !fileList || fileList.length === 0) return;
  try {
    const files = Array.from(fileList);
    const hdrFile = files.find(f => f.name.toLowerCase().endsWith(".hdr"));
    const modelFiles = files.filter(f => f !== hdrFile);
    const mySceneEpoch = modelFiles.length > 0 ? ++sceneEpoch : 0;
    let hdrOk = true;
    if (hdrFile) {
      const myIblEpoch = ++iblEpoch;
      if (hdrFile.size > MAX_SINGLE_FILE_BYTES) {
        showError(`${hdrFile.name}: exceeds 128 MiB browser limit`);
        hdrOk = false;
      } else {
        const hbuf = new Uint8Array(await hdrFile.arrayBuffer());
        if (myIblEpoch === iblEpoch) {
          hdrOk = loadHdrBytes(hbuf, hdrFile.name);
        }
      }
      if (modelFiles.length === 0) return;
    }
    const glb = modelFiles.find(f => f.name.toLowerCase().endsWith(".glb"));
    if (glb) {
      if (glb.size > MAX_SINGLE_FILE_BYTES) {
        showError(`${glb.name}: exceeds 128 MiB browser limit`);
        return;
      }
      const buf = new Uint8Array(await glb.arrayBuffer());
      if (mySceneEpoch === sceneEpoch) {
        packAndLoad("viewer_pack_glb", buf, glb.name, hdrOk);
      }
      return;
    }
    const gltf = modelFiles.find(f => f.name.toLowerCase().endsWith(".gltf"));
    if (!gltf) {
      if (!hdrFile) {
        showError("Please drop a .glb, a .gltf bundle (+ .bin/.ktx2/textures), or a .hdr environment.");
      }
      return;
    }
    const ordered = [gltf, ...modelFiles.filter(f => f !== gltf)];
    const enc = new TextEncoder();
    const parts = [];
    let total = 4;
    for (const f of ordered) {
      if (f.size > MAX_SINGLE_FILE_BYTES || total + f.size > MAX_SINGLE_FILE_BYTES * 2) {
        showError(`${f.name}: exceeds browser bundle size limit`);
        return;
      }
      const rel = f.webkitRelativePath ? f.webkitRelativePath.replace(/^[^/]+\//, "") : f.name;
      const nameBytes = enc.encode(rel);
      const data = new Uint8Array(await f.arrayBuffer());
      if (mySceneEpoch !== sceneEpoch) return;
      parts.push({ nameBytes, data });
      total += 8 + nameBytes.byteLength + data.byteLength;
    }
    const bundle = new Uint8Array(total);
    const dv = new DataView(bundle.buffer);
    dv.setUint32(0, parts.length, true);
    let off = 4;
    for (const p of parts) {
      dv.setUint32(off, p.nameBytes.byteLength, true); off += 4;
      bundle.set(p.nameBytes, off); off += p.nameBytes.byteLength;
      dv.setUint32(off, p.data.byteLength, true); off += 4;
      bundle.set(p.data, off); off += p.data.byteLength;
    }
    if (mySceneEpoch === sceneEpoch) {
      packAndLoad("viewer_pack_gltf_bundle", bundle, gltf.name, hdrOk);
    }
  } catch (e) {
    showError(`File load failed: ${e.message || e}`);
  }
}

function cameraEye() {
  const cp = Math.cos(pitch);
  return [
    target[0] + dist * cp * Math.sin(yaw),
    target[1] + dist * Math.sin(pitch),
    target[2] + dist * cp * Math.cos(yaw),
  ];
}

function renderGpuFrame() {
  if (!glBackend || glBackend.isContextLost() || !glBackend.hasScene() || !gpuSceneSynced) {
    if (!uploadSceneToGpuFromWasm()) {
      renderCpuFrame();
      return;
    }
  }
  if (iblLen > 0 && (!glBackend.hasIbl() || !gpuIblSynced)) {
    if (!uploadIblToGpuFromWasm()) {
      renderCpuFrame();
      return;
    }
  }
  const t0 = performance.now();
  let poseMs = 0;
  if (!poseReady || poseDirty) {
    const pt0 = performance.now();
    new Uint8Array(wasm.memory.buffer, errPtr, ERR_CAP).fill(0);
    const animIdx = poseAnimCount > 0 ? 0 : -1;
    const rc = wasm.viewer_eval_pose(
      scenePtr, sceneLen,
      animIdx, animTime,
      nodeMatsPtr, poseNodeCount * 16,
      visPtr, poseNodeCount,
      jointMatsPtr, poseJointCount * 16,
      errPtr, ERR_CAP,
    );
    poseMs = performance.now() - pt0;
    if (rc !== 0) {
      showError(`Pose error: ${readUtf8(errPtr, ERR_CAP) || rc}`, true);
      return;
    }
    if (poseHasMorphAnims && poseMorphCount > 0 && typeof wasm.viewer_eval_morph_weights === "function") {
      new Uint8Array(wasm.memory.buffer, errPtr, ERR_CAP).fill(0);
      const mrc = wasm.viewer_eval_morph_weights(
        scenePtr, sceneLen,
        animIdx, animTime,
        morphOffPtr, poseNodeCount + 1,
        morphWPtr, poseMorphCount,
        errPtr, ERR_CAP,
      );
      if (mrc < 0) {
        showError(`Morph weight error: ${readUtf8(errPtr, ERR_CAP) || mrc}`, true);
        return;
      }
    }
    poseReady = true;
    poseDirty = false;
    jointsDirty = true;
  }
  const [gw, gh] = computeGpuSize();
  const eye = cameraEye();
  const nodeMats = new Float32Array(wasm.memory.buffer, nodeMatsPtr, poseNodeCount * 16);
  const nodeVis = new Uint8Array(wasm.memory.buffer, visPtr, poseNodeCount);
  const jointMats = poseJointCount > 0
    ? new Float32Array(wasm.memory.buffer, jointMatsPtr, poseJointCount * 16)
    : null;
  const morphOffsets = (poseHasMorphAnims && poseMorphCount > 0)
    ? new Uint32Array(wasm.memory.buffer, morphOffPtr, poseNodeCount + 1)
    : null;
  const morphWeights = (poseHasMorphAnims && poseMorphCount > 0)
    ? new Float32Array(wasm.memory.buffer, morphWPtr, poseMorphCount)
    : null;
  const drawn = glBackend.render({
    w: gw,
    h: gh,
    eye,
    target,
    yfov,
    znear,
    zfar,
    unlit,
    nodeMats,
    nodeVis,
    jointMats,
    jointsDirty,
    morphOffsets,
    morphWeights,
    iblIntensity: 1.0,
  });
  jointsDirty = false;
  const dt = performance.now() - t0;
  if (hasRenderErr) showError("");
  const memMb = (wasm.memory.buffer.byteLength / (1024 * 1024)).toFixed(1);
  const fps = dt > 0.01 ? (1000 / dt).toFixed(0) : "∞";
  const iblFmt = iblLen > 0 && glBackend.getIblFormat() ? ` (${glBackend.getIblFormat()})` : "";
  const iblTag = iblLen > 0 ? ` · IBL: ${iblName}${iblFmt}` : "";
  const poseTag = poseMs > 0.05 ? ` (pose ${poseMs.toFixed(1)} ms)` : "";
  statsEl.textContent = `${modelName} · GPU ${gw}×${gh} · ${dt.toFixed(1)} ms${poseTag} (${fps} fps) · ${drawn}/${sceneTriCount} tris · ${sceneTexCount} tex${iblTag} · ${memMb} MB WASM`;
}

function renderCpuFrame() {
  ensureFrameBuf(cpuWidth, cpuHeight);
  const eye = cameraEye();
  const pf = new Float32Array(wasm.memory.buffer, paramsPtr, 16);
  pf.set([
    eye[0], eye[1], eye[2],
    target[0], target[1], target[2],
    yfov, znear, zfar,
    animTime, 0, unlit ? 1 : 0,
    24, 26, 32, 255,
  ]);
  new Uint8Array(wasm.memory.buffer, errPtr, ERR_CAP).fill(0);
  const t0 = performance.now();
  const rc = iblLen > 0
    ? wasm.viewer_render_packed_ibl(
        scenePtr, sceneLen, iblPtr, iblLen, cpuWidth, cpuHeight,
        paramsPtr, 16,
        framePtr, frameCap,
        statsPtr, 7,
        errPtr, ERR_CAP,
      )
    : wasm.viewer_render_packed(
        scenePtr, sceneLen, cpuWidth, cpuHeight,
        paramsPtr, 16,
        framePtr, frameCap,
        statsPtr, 7,
        errPtr, ERR_CAP,
      );
  const dt = performance.now() - t0;
  if (rc !== 0) {
    showError(`Render error: ${readUtf8(errPtr, ERR_CAP) || rc}`, true);
    return;
  }
  if (hasRenderErr) showError("");
  const src = new Uint8Array(wasm.memory.buffer, framePtr, cpuWidth * cpuHeight * 4);
  imageData.data.set(src);
  ctx.putImageData(imageData, 0, 0);
  const st = new Float64Array(wasm.memory.buffer, statsPtr, 7);
  const memMb = (wasm.memory.buffer.byteLength / (1024 * 1024)).toFixed(1);
  const fps = dt > 0.01 ? (1000 / dt).toFixed(0) : "∞";
  const iblTag = iblLen > 0 ? ` · IBL: ${iblName}` : "";
  statsEl.textContent = `${modelName} · CPU ${cpuWidth}×${cpuHeight} · ${dt.toFixed(1)} ms (${fps} fps) · ${Math.round(st[2])}/${Math.round(st[1])} tris · ${Math.round(st[4])} tex${iblTag} · ${memMb} MB WASM`;
}

function renderFrame() {
  if (!wasm || !hasScene) return;
  try {
    if (useGpu) renderGpuFrame();
    else renderCpuFrame();
  } catch (e) {
    if (useGpu) {
      showError(`WebGL2 render error (falling back to CPU): ${e.message || e}`);
      useGpu = false;
      syncBackendUi();
      needsRender = true;
    } else {
      hasScene = false;
      showError(`Render trap: ${e.message || e}`);
    }
  }
}

function tick(now) {
  if (!lastFrameMs) lastFrameMs = now;
  const elapsed = Math.min((now - lastFrameMs) / 1000, 0.1);
  lastFrameMs = now;
  if (hasScene) {
    if (playing && animDuration > 0) {
      animTime = (animTime + elapsed) % animDuration;
      poseDirty = true;
      needsRender = true;
    }
    if (needsRender) {
      needsRender = false;
      renderFrame();
    }
  }
  requestAnimationFrame(tick);
}

function bindCanvasInput(el) {
  el.addEventListener("pointerdown", e => {
    dragging = true; lastX = e.clientX; lastY = e.clientY;
    el.setPointerCapture(e.pointerId);
  });
  el.addEventListener("pointermove", e => {
    if (!dragging) return;
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    yaw -= dx * 0.008;
    pitch = Math.max(-1.48, Math.min(1.48, pitch + dy * 0.008));
    needsRender = true;
  });
  el.addEventListener("pointerup", () => { dragging = false; });
  el.addEventListener("pointercancel", () => { dragging = false; });
  el.addEventListener("wheel", e => {
    e.preventDefault();
    dist = Math.max(0.05, Math.min(baseDist * 10, dist * Math.exp(e.deltaY * 0.001)));
    needsRender = true;
  }, { passive: false });
}

bindCanvasInput(glCanvas);
bindCanvasInput(cpuCanvas);

if (typeof ResizeObserver === "function") {
  new ResizeObserver(() => {
    if (useGpu && hasScene) needsRender = true;
  }).observe(stage);
} else {
  window.addEventListener("resize", () => {
    if (useGpu && hasScene) needsRender = true;
  });
}

playBtn.addEventListener("click", () => {
  playing = !playing;
  playBtn.textContent = playing ? "Pause" : "Play";
  playBtn.classList.toggle("active", playing);
});
modeBtn.addEventListener("click", () => {
  unlit = !unlit;
  modeBtn.textContent = unlit ? "Unlit" : "PBR";
  modeBtn.classList.toggle("active", unlit);
  needsRender = true;
});
backendBtn.addEventListener("click", () => {
  if (!glBackend || glBackend.isContextLost()) return;
  useGpu = !useGpu;
  syncBackendUi();
  if (useGpu && hasScene && (!glBackend.hasScene() || !gpuSceneSynced)) {
    uploadSceneToGpuFromWasm();
  }
  if (useGpu && iblLen > 0 && (!glBackend.hasIbl() || !gpuIblSynced)) {
    uploadIblToGpuFromWasm();
  } else if (useGpu && iblLen === 0 && glBackend.hasIbl()) {
    glBackend.disposeIbl();
    gpuIblSynced = false;
  }
  needsRender = true;
});
clearIblBtn.addEventListener("click", () => {
  iblEpoch++;
  const oldPtr = iblPtr, oldCap = iblCap;
  iblPtr = 0; iblCap = 0; iblLen = 0; iblName = "";
  freeIfSet(oldPtr, oldCap);
  gpuIblSynced = false;
  if (glBackend && !glBackend.isContextLost()) {
    glBackend.disposeIbl();
  }
  clearIblBtn.hidden = true;
  clearIblBtn.textContent = "Clear IBL";
  needsRender = true;
  if (!hasScene) {
    statsEl.textContent = "IBL cleared";
  }
});
resetBtn.addEventListener("click", () => {
  yaw = 0.55; pitch = 0.25; dist = baseDist; target = [...baseTarget];
  needsRender = true;
});
resSel.addEventListener("change", () => {
  if (resSel.value === "auto") return;
  lastCpuResValue = resSel.value;
  const [w, h] = resSel.value.split("x").map(Number);
  cpuWidth = w; cpuHeight = h; needsRender = true;
});
fileInput.addEventListener("change", async () => {
  await handleFiles(fileInput.files);
  fileInput.value = "";
});

stage.addEventListener("dragover", e => { e.preventDefault(); dropHint.classList.add("drag"); });
stage.addEventListener("dragleave", () => dropHint.classList.remove("drag"));
stage.addEventListener("drop", e => {
  e.preventDefault();
  dropHint.classList.remove("drag");
  handleFiles(e.dataTransfer.files);
});

async function fetchSameOriginLimited(rawUrl, kind) {
  let resolved;
  try {
    resolved = new URL(rawUrl, location.href);
  } catch {
    showError(`Invalid ${kind} URL: ${rawUrl}`);
    return null;
  }
  if ((resolved.protocol !== "https:" && resolved.protocol !== "http:") || resolved.origin !== location.origin) {
    showError(`Blocked cross-origin or disallowed ${kind} URL: ${rawUrl}`);
    return null;
  }
  const resp = await fetch(resolved.href);
  if (!resp.ok) {
    showError(`Failed to fetch ${kind} ${rawUrl}: HTTP ${resp.status}`);
    return null;
  }
  const cl = resp.headers.get("content-length");
  if (cl !== null && Number.isFinite(Number(cl)) && Number(cl) > MAX_SINGLE_FILE_BYTES) {
    showError(`${kind} ${rawUrl}: exceeds 128 MiB browser limit`);
    return null;
  }
  const buf = new Uint8Array(await resp.arrayBuffer());
  if (buf.byteLength > MAX_SINGLE_FILE_BYTES) {
    showError(`${kind} ${rawUrl}: exceeds 128 MiB browser limit`);
    return null;
  }
  return { bytes: buf, label: resolved.pathname.split("/").pop() || kind };
}

async function init() {
  if (window.BloodGLBackend && typeof window.BloodGLBackend.createBackend === "function") {
    glBackend = window.BloodGLBackend.createBackend(glCanvas, {
      onContextLost: () => {
        useGpu = false;
        gpuSceneSynced = false;
        gpuIblSynced = false;
        syncBackendUi();
        showError("WebGL2 context lost — switched to CPU software renderer.");
      },
      onContextRestored: () => {
        const sOk = !hasScene || uploadSceneToGpuFromWasm();
        const iOk = iblLen <= 0 || uploadIblToGpuFromWasm();
        if (sOk && iOk) showError("");
        syncBackendUi();
        needsRender = true;
      },
    });
  }
  useGpu = !!(glBackend && !glBackend.isContextLost());
  syncBackendUi();

  try {
    const resp = await fetch("gltf_web_viewer.wasm");
    const bytes = await resp.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, {});
    wasm = instance.exports;
    if (typeof wasm.__wasm_call_ctors === "function") wasm.__wasm_call_ctors();
    paramsPtr = alloc(16 * 4);
    statsPtr = alloc(7 * 8);
    camOutPtr = alloc(11 * 4);
    errPtr = alloc(ERR_CAP);
    ensureFrameBuf(cpuWidth, cpuHeight);
    const modeLabel = useGpu ? "WebGL2 GPU" : "CPU";
    statsEl.textContent = `Ready (${modeLabel}) · ${(bytes.byteLength / 1024).toFixed(0)} KB WASM (0 imports)`;

    requestAnimationFrame(tick);

    const qs = new URLSearchParams(location.search);
    const envUrl = qs.get("env");
    const demo = qs.get("demo");
    const mySceneEpoch = demo ? ++sceneEpoch : 0;
    let envOk = true;
    if (envUrl) {
      const myIblEpoch = ++iblEpoch;
      const fetched = await fetchSameOriginLimited(envUrl, "env");
      if (myIblEpoch === iblEpoch) {
        envOk = fetched ? loadHdrBytes(fetched.bytes, fetched.label) : false;
      }
    }
    if (demo) {
      const fetched = await fetchSameOriginLimited(demo, "demo");
      if (mySceneEpoch === sceneEpoch && fetched) {
        packAndLoad("viewer_pack_glb", fetched.bytes, fetched.label, envOk);
      }
    }
  } catch (e) {
    showError(`WASM init failed: ${e.message}`);
    statsEl.textContent = "Error";
  }
}

init();

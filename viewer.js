"use strict";

// Thin browser bridge for blood-gltf-viewer (zero 3D math in JS).
// All parsing, meshopt decompression, image decoding, animation, skinning,
// and PBR rasterization run inside `gltf_web_viewer.wasm` with zero imports.

const canvas = document.getElementById("view");
const ctx = canvas.getContext("2d");
const statsEl = document.getElementById("stats");
const errEl = document.getElementById("error");
const dropHint = document.getElementById("drop-hint");
const playBtn = document.getElementById("play-btn");
const modeBtn = document.getElementById("mode-btn");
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

let width = 480;
let height = 360;
let imageData = ctx.createImageData(width, height);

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
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
    imageData = ctx.createImageData(w, h);
  }
}

function writeBytes(src) {
  const p = alloc(src.byteLength || 16);
  new Uint8Array(wasm.memory.buffer, p, src.byteLength).set(src);
  return p;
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
    animDuration = cf[10];
    animTime = 0;
    modelName = label;
    hasScene = true;
    needsRender = true;
    dropHint.classList.add("hidden");
    const loadMs = (performance.now() - t0).toFixed(1);
    statsEl.textContent = `${label} loaded in ${loadMs} ms · ${Math.round(cf[8])} tris · ${Math.round(cf[9])} tex`;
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
      const mySceneEpoch = ++sceneEpoch;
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
    const mySceneEpoch = ++sceneEpoch;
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

function renderFrame() {
  if (!wasm || !hasScene) return;
  try {
    ensureFrameBuf(width, height);
    const cp = Math.cos(pitch);
    const ex = target[0] + dist * cp * Math.sin(yaw);
    const ey = target[1] + dist * Math.sin(pitch);
    const ez = target[2] + dist * cp * Math.cos(yaw);
    const pf = new Float32Array(wasm.memory.buffer, paramsPtr, 16);
    pf.set([
      ex, ey, ez,
      target[0], target[1], target[2],
      yfov, znear, zfar,
      animTime, 0, unlit ? 1 : 0,
      24, 26, 32, 255,
    ]);
    new Uint8Array(wasm.memory.buffer, errPtr, ERR_CAP).fill(0);
    const t0 = performance.now();
    const rc = iblLen > 0
      ? wasm.viewer_render_packed_ibl(
          scenePtr, sceneLen, iblPtr, iblLen, width, height,
          paramsPtr, 16,
          framePtr, frameCap,
          statsPtr, 7,
          errPtr, ERR_CAP,
        )
      : wasm.viewer_render_packed(
          scenePtr, sceneLen, width, height,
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
    const src = new Uint8Array(wasm.memory.buffer, framePtr, width * height * 4);
    imageData.data.set(src);
    ctx.putImageData(imageData, 0, 0);
    const st = new Float64Array(wasm.memory.buffer, statsPtr, 7);
    const memMb = (wasm.memory.buffer.byteLength / (1024 * 1024)).toFixed(1);
    const fps = dt > 0.01 ? (1000 / dt).toFixed(0) : "∞";
    const iblTag = iblLen > 0 ? ` · IBL: ${iblName}` : "";
    statsEl.textContent = `${modelName} · ${width}×${height} · ${dt.toFixed(1)} ms (${fps} fps) · ${Math.round(st[2])}/${Math.round(st[1])} tris · ${Math.round(st[4])} tex${iblTag} · ${memMb} MB WASM`;
  } catch (e) {
    hasScene = false;
    showError(`Render trap: ${e.message || e}`);
  }
}

function tick(now) {
  if (!lastFrameMs) lastFrameMs = now;
  const elapsed = Math.min((now - lastFrameMs) / 1000, 0.1);
  lastFrameMs = now;
  if (hasScene) {
    if (playing && animDuration > 0) {
      animTime = (animTime + elapsed) % animDuration;
      needsRender = true;
    }
    if (needsRender) {
      needsRender = false;
      renderFrame();
    }
  }
  requestAnimationFrame(tick);
}

canvas.addEventListener("pointerdown", e => {
  dragging = true; lastX = e.clientX; lastY = e.clientY;
  canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener("pointermove", e => {
  if (!dragging) return;
  const dx = e.clientX - lastX, dy = e.clientY - lastY;
  lastX = e.clientX; lastY = e.clientY;
  yaw -= dx * 0.008;
  pitch = Math.max(-1.48, Math.min(1.48, pitch + dy * 0.008));
  needsRender = true;
});
canvas.addEventListener("pointerup", () => { dragging = false; });
canvas.addEventListener("wheel", e => {
  e.preventDefault();
  dist = Math.max(0.05, Math.min(baseDist * 10, dist * Math.exp(e.deltaY * 0.001)));
  needsRender = true;
}, { passive: false });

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
clearIblBtn.addEventListener("click", () => {
  iblEpoch++;
  const oldPtr = iblPtr, oldCap = iblCap;
  iblPtr = 0; iblCap = 0; iblLen = 0; iblName = "";
  freeIfSet(oldPtr, oldCap);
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
  const [w, h] = resSel.value.split("x").map(Number);
  width = w; height = h; needsRender = true;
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
    ensureFrameBuf(width, height);
    statsEl.textContent = `Ready · ${(bytes.byteLength / 1024).toFixed(0)} KB WASM (0 imports)`;

    requestAnimationFrame(tick);

    const qs = new URLSearchParams(location.search);
    const envUrl = qs.get("env");
    let envOk = true;
    if (envUrl) {
      const myIblEpoch = ++iblEpoch;
      const fetched = await fetchSameOriginLimited(envUrl, "env");
      if (myIblEpoch === iblEpoch) {
        envOk = fetched ? loadHdrBytes(fetched.bytes, fetched.label) : false;
      }
    }
    const demo = qs.get("demo");
    if (demo) {
      const mySceneEpoch = ++sceneEpoch;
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

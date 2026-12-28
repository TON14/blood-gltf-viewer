#!/usr/bin/env node
// Node.js WASM smoke test for blood-gltf-viewer.
// Asserts zero WASM imports, packs Khronos Draco + core sample models through
// the live gltf_web_viewer.wasm ABI, validates BSVN v1 via the live web/gl_backend.js
// parseBsvn parser, and verifies viewer_eval_pose produces finite matrices.

import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import zlib from "node:zlib";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, "..", "..");

const ERR_CAP = 1024;
const DEFAULT_SCENE_CAP = 16 * 1024 * 1024;
const MAX_PACKED_BYTES = 512 * 1024 * 1024;

const DRACO_MODELS = [
  { id: "ABeautifulGame", rel: "ABeautifulGame/glTF-Binary-KTX-ETC1S-Draco/ABeautifulGame.glb" },
  { id: "Avocado", rel: "Avocado/glTF-Draco/Avocado.gltf" },
  { id: "BarramundiFish", rel: "BarramundiFish/glTF-Draco/BarramundiFish.gltf" },
  { id: "BoomBox", rel: "BoomBox/glTF-Draco/BoomBox.gltf" },
  { id: "Box", rel: "Box/glTF-Draco/Box.gltf" },
  { id: "BrainStem", rel: "BrainStem/glTF-Draco/BrainStem.gltf" },
  { id: "CarConcept", rel: "CarConcept/glTF-KTX-BasisU-Draco/CarConcept.gltf" },
  { id: "CesiumMan", rel: "CesiumMan/glTF-Draco/CesiumMan.gltf" },
  { id: "CesiumMilkTruck", rel: "CesiumMilkTruck/glTF-Draco/CesiumMilkTruck.gltf" },
  { id: "Corset", rel: "Corset/glTF-Draco/Corset.gltf" },
  { id: "Duck", rel: "Duck/glTF-Draco/Duck.gltf" },
  { id: "Lantern", rel: "Lantern/glTF-Draco/Lantern.gltf" },
  { id: "MorphPrimitivesTest", rel: "MorphPrimitivesTest/glTF-Draco/MorphPrimitivesTest.gltf" },
  { id: "RiggedFigure", rel: "RiggedFigure/glTF-Draco/RiggedFigure.gltf" },
  { id: "RiggedSimple", rel: "RiggedSimple/glTF-Draco/RiggedSimple.gltf" },
  {
    id: "SunglassesKhronos",
    rel: "SunglassesKhronos/glTF-Draco/SunglassesKhronos.gltf",
    expectErrorSubstring: "unsupported required extension",
    expectRequiredExt: "EXT_texture_webp",
  },
  { id: "VirtualCity", rel: "VirtualCity/glTF-Draco/VirtualCity.gltf" },
  { id: "WaterBottle", rel: "WaterBottle/glTF-Draco/WaterBottle.gltf" },
];

const CORE_MODELS = [
  { id: "BoxTextured_glb", rel: "BoxTextured/glTF-Binary/BoxTextured.glb" },
  { id: "DamagedHelmet_glb", rel: "DamagedHelmet/glTF-Binary/DamagedHelmet.glb" },
  { id: "CesiumMan_glb", rel: "CesiumMan/glTF-Binary/CesiumMan.glb", checkMotion: true },
];

const QUICK_IDS = new Set(["Box", "Avocado", "SunglassesKhronos", "BoxTextured_glb"]);

// BSVN v1 header offsets (verified against render/pack.blood and web/gl_backend.js parseBsvn):
// 0..4 magic, 4..8 version, 8 has_bounds, 9..21 bounds_lo, 21..33 bounds_hi,
// 33..41 tri_count (u64 LE), 41..49 tex_decoded (u64 LE), 49..57 tex_skipped (u64 LE), 57..61 anim_duration (f32 LE)
const BSVN_HEADER_MIN_BYTES = 61;
const BSVN_OFF_TRI_COUNT = 33;
const BSVN_OFF_TEX_DECODED = 41;
const BSVN_OFF_TEX_SKIPPED = 49;

function parseArgs(argv) {
  const args = {
    wasm: "",
    glBackend: path.join(REPO_ROOT, "web", "gl_backend.js"),
    modelsDir: "",
    quick: false,
    report: "",
  };
  const takeVal = (flag, idx) => {
    if (idx >= argv.length || !argv[idx] || argv[idx].startsWith("--")) {
      throw new Error(`${flag} requires a value`);
    }
    return argv[idx];
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--wasm") args.wasm = takeVal(a, ++i);
    else if (a === "--gl-backend") args.glBackend = takeVal(a, ++i);
    else if (a === "--models-dir") args.modelsDir = takeVal(a, ++i);
    else if (a === "--quick") args.quick = true;
    else if (a === "--report") args.report = takeVal(a, ++i);
    else throw new Error(`unknown argument: ${a}`);
  }
  if (!args.wasm) throw new Error("--wasm <path> is required");
  if (!args.modelsDir) throw new Error("--models-dir <path> is required");
  return args;
}

function loadParseBsvn(glBackendPath) {
  const src = fs.readFileSync(glBackendPath, "utf8");
  const ctx = vm.createContext({
    window: {},
    console,
    TextDecoder,
    TextEncoder,
    DataView,
    ArrayBuffer,
    Uint8Array,
    Int8Array,
    Uint16Array,
    Int16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    Float64Array,
    Math,
    Number,
    Infinity,
    NaN,
    isFinite,
    isNaN,
  });
  vm.runInContext(src, ctx, { filename: glBackendPath });
  const parseBsvn = ctx.window?.BloodGLBackend?.parseBsvn;
  if (typeof parseBsvn !== "function") {
    throw new Error(`parseBsvn not exported from ${glBackendPath}`);
  }
  return parseBsvn;
}

function sanitizeRelative(uri) {
  const decoded = decodeURIComponent(uri);
  if (path.isAbsolute(decoded) || decoded.includes("\\")) {
    throw new Error(`unsafe glTF URI: ${uri}`);
  }
  const parts = path.posix.normalize(decoded).split("/");
  if (parts.some((p) => p === "..")) {
    throw new Error(`escaping glTF URI: ${uri}`);
  }
  return parts.join("/");
}

function buildGltfBundle(gltfPath) {
  const baseDir = path.dirname(gltfPath);
  const gltfBytes = fs.readFileSync(gltfPath);
  const doc = JSON.parse(gltfBytes.toString("utf8"));
  const uris = new Set();
  for (const sec of ["buffers", "images"]) {
    for (const item of doc[sec] || []) {
      if (item && typeof item.uri === "string" && item.uri.length > 0 && !item.uri.startsWith("data:")) {
        uris.add(sanitizeRelative(item.uri));
      }
    }
  }
  const enc = new TextEncoder();
  const parts = [{ nameBytes: enc.encode(path.basename(gltfPath)), data: gltfBytes }];
  let total = 4 + 8 + parts[0].nameBytes.byteLength + parts[0].data.byteLength;
  for (const rel of uris) {
    const full = path.join(baseDir, rel);
    const data = fs.readFileSync(full);
    const nameBytes = enc.encode(rel);
    parts.push({ nameBytes, data });
    total += 8 + nameBytes.byteLength + data.byteLength;
  }
  const bundle = new Uint8Array(total);
  const dv = new DataView(bundle.buffer);
  dv.setUint32(0, parts.length, true);
  let off = 4;
  for (const p of parts) {
    dv.setUint32(off, p.nameBytes.byteLength, true);
    off += 4;
    bundle.set(p.nameBytes, off);
    off += p.nameBytes.byteLength;
    dv.setUint32(off, p.data.byteLength, true);
    off += 4;
    bundle.set(p.data, off);
    off += p.data.byteLength;
  }
  return bundle;
}

function main() {
  const args = parseArgs(process.argv.slice(2));
  const wasmBytes = fs.readFileSync(args.wasm);
  const rawBytes = wasmBytes.byteLength;
  const gzipBytes = zlib.gzipSync(wasmBytes, { level: 9 }).byteLength;

  const mod = new WebAssembly.Module(wasmBytes);
  const imports = WebAssembly.Module.imports(mod);
  if (imports.length !== 0) {
    const names = imports.map((i) => `${i.module}.${i.name} (${i.kind})`).join(", ");
    throw new Error(`Expected 0 WASM imports, got ${imports.length}: ${names}`);
  }
  console.log(`WASM OK: raw=${rawBytes} B, gzip=${gzipBytes} B, imports=0`);

  const instance = new WebAssembly.Instance(mod, {});
  const wasm = instance.exports;
  for (const req of [
    "memory",
    "blood_alloc",
    "blood_free",
    "viewer_pack_glb",
    "viewer_pack_gltf_bundle",
    "viewer_default_camera",
    "viewer_eval_pose",
  ]) {
    if (!(req in wasm)) throw new Error(`Missing required WASM export: ${req}`);
  }

  const parseBsvn = loadParseBsvn(args.glBackend);
  const dec = new TextDecoder();

  function alloc(size) {
    const p = wasm.blood_alloc(size, 16) >>> 0;
    if (!p) throw new Error(`blood_alloc(${size}) returned 0`);
    return p;
  }
  function free(ptr, cap) {
    if (ptr && cap) wasm.blood_free(ptr, cap);
  }
  function readErr(ptr) {
    const u8 = new Uint8Array(wasm.memory.buffer, ptr, ERR_CAP);
    const end = u8.indexOf(0);
    return dec.decode(u8.subarray(0, end < 0 ? ERR_CAP : end)).trim();
  }

  const allSpecs = [
    ...DRACO_MODELS.map((s) => ({ ...s, group: "draco" })),
    ...CORE_MODELS.map((s) => ({ ...s, group: "core" })),
  ].filter((s) => !args.quick || QUICK_IDS.has(s.id));

  const results = [];
  let checked = 0;
  let fails = 0;
  let falseAccepts = 0;
  let dracoPassed = 0;
  let dracoExpectedReject = 0;
  let dracoTotal = 0;

  for (const spec of allSpecs) {
    const fullPath = path.join(args.modelsDir, spec.rel);
    if (!fs.existsSync(fullPath)) {
      fails++;
      if (spec.group === "draco") dracoTotal++;
      console.log(`  FAIL ${spec.id.padEnd(20)} missing file: ${fullPath}`);
      results.push({ id: spec.id, group: spec.group, status: "fail", error: `missing file: ${fullPath}` });
      continue;
    }

    checked++;
    if (spec.group === "draco") dracoTotal++;

    const isGlb = fullPath.toLowerCase().endsWith(".glb");
    const packFn = isGlb ? "viewer_pack_glb" : "viewer_pack_gltf_bundle";
    const input = isGlb ? new Uint8Array(fs.readFileSync(fullPath)) : buildGltfBundle(fullPath);

    let inPtr = 0;
    let outPtr = 0;
    let outCap = 0;
    let errPtr = 0;
    let camPtr = 0;
    let nmPtr = 0;
    let nmCap = 0;
    let visPtr = 0;
    let visCap = 0;
    let jmPtr = 0;
    let jmCap = 0;

    try {
      const t0 = performance.now();
      inPtr = alloc(input.byteLength);
      new Uint8Array(wasm.memory.buffer, inPtr, input.byteLength).set(input);
      errPtr = alloc(ERR_CAP);
      outCap = DEFAULT_SCENE_CAP;
      outPtr = alloc(outCap);
      new Uint8Array(wasm.memory.buffer, errPtr, ERR_CAP).fill(0);

      let rc = Number(wasm[packFn](inPtr, input.byteLength, outPtr, outCap, errPtr, ERR_CAP));
      let retried = false;
      if (rc < 0) {
        const need = -rc;
        if (need > MAX_PACKED_BYTES) {
          throw new Error(`packed buffer too large: ${need} bytes`);
        }
        retried = true;
        free(outPtr, outCap);
        outPtr = 0;
        outCap = need;
        outPtr = alloc(outCap);
        new Uint8Array(wasm.memory.buffer, errPtr, ERR_CAP).fill(0);
        rc = Number(wasm[packFn](inPtr, input.byteLength, outPtr, outCap, errPtr, ERR_CAP));
      }
      const packMs = performance.now() - t0;

      if (spec.expectErrorSubstring) {
        if (spec.expectRequiredExt) {
          const gltfDoc = JSON.parse(fs.readFileSync(fullPath, "utf8"));
          const reqExts = Array.isArray(gltfDoc.extensionsRequired) ? gltfDoc.extensionsRequired : [];
          if (!reqExts.includes(spec.expectRequiredExt)) {
            fails++;
            console.log(`  FAIL ${spec.id.padEnd(20)} fixture missing expected extensionsRequired=${spec.expectRequiredExt}`);
            results.push({
              id: spec.id,
              group: spec.group,
              status: "fail",
              error: `fixture missing extensionsRequired ${spec.expectRequiredExt}`,
            });
            continue;
          }
        }
        const errMsg = readErr(errPtr);
        if (rc > 0) {
          falseAccepts++;
          fails++;
          console.log(`  FAIL ${spec.id.padEnd(20)} unexpectedly succeeded (expected ${spec.expectErrorSubstring})`);
          results.push({
            id: spec.id,
            group: spec.group,
            status: "fail",
            false_accept: true,
            error: `expected rejection containing ${spec.expectErrorSubstring}`,
          });
        } else if (!errMsg.includes(spec.expectErrorSubstring)) {
          fails++;
          console.log(`  FAIL ${spec.id.padEnd(20)} wrong rejection: ${errMsg}`);
          results.push({
            id: spec.id,
            group: spec.group,
            status: "fail",
            error: `wrong rejection: ${errMsg}`,
          });
        } else {
          if (spec.group === "draco") dracoExpectedReject++;
          const tag = spec.expectRequiredExt ? `${spec.expectRequiredExt}: ${errMsg}` : errMsg;
          console.log(`  PASS ${spec.id.padEnd(20)} expected reject (${tag}) ${packMs.toFixed(1)}ms`);
          results.push({
            id: spec.id,
            group: spec.group,
            status: "expected_reject_pass",
            message: errMsg,
            required_ext: spec.expectRequiredExt || null,
            pack_ms: Number(packMs.toFixed(1)),
          });
        }
        continue;
      }

      if (rc <= 0) {
        const errMsg = readErr(errPtr) || `rc=${rc}`;
        fails++;
        console.log(`  FAIL ${spec.id.padEnd(20)} pack failed: ${errMsg}`);
        results.push({ id: spec.id, group: spec.group, status: "fail", error: errMsg });
        continue;
      }

      camPtr = alloc(11 * 4);
      const camRc = wasm.viewer_default_camera(outPtr, rc, 0.55, 0.25, 2.3, 0.7853981633974483, camPtr, 11);
      if (camRc !== 0) throw new Error(`viewer_default_camera failed (${camRc})`);
      const camVals = new Float32Array(wasm.memory.buffer, camPtr, 11);
      for (let i = 0; i < 11; i++) {
        if (!Number.isFinite(camVals[i])) throw new Error(`non-finite camera value at [${i}]`);
      }

      // Parse BSVN header counts and full scene via live web/gl_backend.js
      const packedCopy = new Uint8Array(wasm.memory.buffer, outPtr, rc).slice();
      if (packedCopy.byteLength < BSVN_HEADER_MIN_BYTES) {
        throw new Error(`BSVN buffer too short for header (${packedCopy.byteLength} < ${BSVN_HEADER_MIN_BYTES})`);
      }
      const hdv = new DataView(packedCopy.buffer, packedCopy.byteOffset, packedCopy.byteLength);
      const hdrTriCount = hdv.getBigUint64(BSVN_OFF_TRI_COUNT, true);
      const hdrTexDecoded = hdv.getBigUint64(BSVN_OFF_TEX_DECODED, true);
      const hdrTexSkipped = hdv.getBigUint64(BSVN_OFF_TEX_SKIPPED, true);
      const triCount = Math.round(camVals[8]);
      const texCount = Math.round(camVals[9]);
      if (hdrTriCount <= 0n || triCount <= 0) {
        throw new Error(`empty geometry: hdrTriCount=${hdrTriCount} camTriCount=${triCount}`);
      }
      if (Number(hdrTriCount) !== triCount) {
        throw new Error(`BSVN tri_count mismatch: header=${hdrTriCount} vs camera=${triCount}`);
      }
      if (Number(hdrTexDecoded) !== texCount) {
        throw new Error(`BSVN tex_decoded mismatch: header=${hdrTexDecoded} vs camera=${texCount}`);
      }
      if (hdrTexSkipped !== 0n) {
        throw new Error(`BSVN reported skipped textures: tex_skipped=${hdrTexSkipped}`);
      }

      const parsed = parseBsvn(packedCopy);
      if (!parsed.nodes.length || !parsed.meshes.length) {
        throw new Error(`empty BSVN scene (nodes=${parsed.nodes.length}, meshes=${parsed.meshes.length})`);
      }
      let totalPrims = 0;
      let totalVerts = 0;
      let totalIndices = 0;
      for (const prims of parsed.meshes) {
        for (const prim of prims) {
          totalPrims++;
          totalVerts += prim.npos;
          totalIndices += prim.indices.length;
          if (prim.positions.length !== prim.npos * 3) {
            throw new Error(`BSVN prim position length mismatch (${prim.positions.length} != ${prim.npos * 3})`);
          }
          if (prim.indices.length % 3 !== 0) {
            throw new Error(`BSVN prim indices not triangle-aligned (${prim.indices.length})`);
          }
        }
      }
      if (totalPrims === 0 || totalVerts === 0 || totalIndices === 0) {
        throw new Error(`empty BSVN mesh payload (prims=${totalPrims}, verts=${totalVerts}, indices=${totalIndices})`);
      }

      const nodeCount = parsed.nodes.length;
      const totalJoints = parsed.totalJoints;
      nmCap = Math.max(16, nodeCount * 16 * 4);
      visCap = Math.max(16, nodeCount);
      jmCap = Math.max(16, totalJoints * 16 * 4);
      nmPtr = alloc(nmCap);
      visPtr = alloc(visCap);
      jmPtr = alloc(jmCap);

      if (spec.checkMotion && parsed.animCount <= 0) {
        throw new Error(`checkMotion expected animation clips, got animCount=${parsed.animCount}`);
      }
      const animIdx = parsed.animCount > 0 ? 0 : -1;
      const evalTime = (t) => {
        new Uint8Array(wasm.memory.buffer, errPtr, ERR_CAP).fill(0);
        const prc = wasm.viewer_eval_pose(
          outPtr, rc, animIdx, t,
          nmPtr, nodeCount * 16,
          visPtr, nodeCount,
          jmPtr, totalJoints * 16,
          errPtr, ERR_CAP,
        );
        if (prc !== 0) throw new Error(`viewer_eval_pose failed (${prc}): ${readErr(errPtr)}`);
        const nm = new Float32Array(wasm.memory.buffer, nmPtr, nodeCount * 16).slice();
        const vis = new Uint8Array(wasm.memory.buffer, visPtr, nodeCount).slice();
        const jm = new Float32Array(wasm.memory.buffer, jmPtr, totalJoints * 16).slice();
        for (let i = 0; i < nm.length; i++) {
          if (!Number.isFinite(nm[i])) throw new Error(`non-finite node matrix element [${i}]`);
        }
        for (let i = 0; i < jm.length; i++) {
          if (!Number.isFinite(jm[i])) throw new Error(`non-finite joint matrix element [${i}]`);
        }
        let anyVis = false;
        for (let i = 0; i < vis.length; i++) {
          if (vis[i] !== 0 && vis[i] !== 1) throw new Error(`invalid vis flag ${vis[i]} at node ${i}`);
          if (vis[i] === 1) anyVis = true;
        }
        if (!anyVis) throw new Error("zero visible nodes after viewer_eval_pose");
        return { nm, jm };
      };

      const p0 = evalTime(0.0);
      let motionDelta = null;
      if (spec.checkMotion) {
        const p1 = evalTime(0.5);
        let maxDiff = 0;
        for (let i = 0; i < p0.jm.length; i++) {
          maxDiff = Math.max(maxDiff, Math.abs(p1.jm[i] - p0.jm[i]));
        }
        for (let i = 0; i < p0.nm.length; i++) {
          maxDiff = Math.max(maxDiff, Math.abs(p1.nm[i] - p0.nm[i]));
        }
        if (maxDiff < 1e-4) {
          throw new Error(`animation pose did not change between t=0.0 and t=0.5 (maxDiff=${maxDiff})`);
        }
        motionDelta = Number(maxDiff.toFixed(4));
      }

      if (spec.group === "draco") dracoPassed++;
      const memMB = (wasm.memory.buffer.byteLength / 1048576).toFixed(1);
      const extra = motionDelta !== null ? ` motion=${motionDelta}` : "";
      console.log(
        `  PASS ${spec.id.padEnd(20)} tris=${String(triCount).padStart(7)} tex=${String(texCount).padStart(2)}/0 ` +
        `nodes=${String(nodeCount).padStart(3)} joints=${String(totalJoints).padStart(3)} ` +
        `bsvn=${(rc / 1048576).toFixed(2)}MB pack=${packMs.toFixed(1)}ms` +
        `${retried ? "(retry)" : ""} mem=${memMB}MB${extra}`
      );
      results.push({
        id: spec.id,
        group: spec.group,
        status: "pass",
        tris: triCount,
        tex: texCount,
        tex_skipped: Number(hdrTexSkipped),
        prims: totalPrims,
        verts: totalVerts,
        indices: totalIndices,
        nodes: nodeCount,
        joints: totalJoints,
        anims: parsed.animCount,
        in_bytes: input.byteLength,
        packed_bytes: rc,
        pack_ms: Number(packMs.toFixed(1)),
        retried,
        wasm_mem_mb: Number(memMB),
        motion_delta: motionDelta,
      });
    } catch (e) {
      fails++;
      console.log(`  FAIL ${spec.id.padEnd(20)} ${e.message || e}`);
      results.push({ id: spec.id, group: spec.group, status: "fail", error: String(e.message || e) });
    } finally {
      free(jmPtr, jmCap);
      free(visPtr, visCap);
      free(nmPtr, nmCap);
      free(camPtr, camPtr ? 11 * 4 : 0);
      free(outPtr, outCap);
      free(errPtr, errPtr ? ERR_CAP : 0);
      free(inPtr, inPtr ? input.byteLength : 0);
    }
  }

  if (checked === 0) {
    throw new Error("Zero models checked in wasm_smoke.mjs");
  }

  const report = {
    schema: "viewer_wasm_smoke_v1",
    wasm_raw_bytes: rawBytes,
    wasm_gzip_bytes: gzipBytes,
    imports: 0,
    checked,
    fails,
    false_accepts: falseAccepts,
    draco_passed: dracoPassed,
    draco_expected_reject: dracoExpectedReject,
    draco_total: dracoTotal,
    results,
  };
  console.log(
    `Summary: checked=${checked} draco=${dracoPassed}/${dracoTotal} ` +
    `(expected_reject=${dracoExpectedReject}) fails=${fails} false_accepts=${falseAccepts}`
  );
  if (args.report) {
    fs.mkdirSync(path.dirname(path.resolve(args.report)), { recursive: true });
    fs.writeFileSync(args.report, JSON.stringify(report, null, 2) + "\n");
  }
  process.exit(fails > 0 || falseAccepts > 0 ? 1 : 0);
}

main();

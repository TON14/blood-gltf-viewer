#!/usr/bin/env python3
"""Benchmark runner for blood-gltf-viewer (schema: blood-bench-v1).

Measures:
  1. WASM artifact size (raw, gzip-9) and zero-import check
  2. Node.js V8 WASM peak memory, viewer_pack_glb, and viewer_eval_pose throughput
     on DamagedHelmet.glb, CesiumMan.glb, and ABeautifulGame.glb (fresh instance per model)
  3. Native CPU PBR rasterizer scaling: sequential vs PoolTasks 1/2/4/8T (BLOOD_THREADS)
  4. Native BSVN v2 unpack_scene_pose and eval_pose throughput
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, ".."))

MODELS = [
    ("DamagedHelmet", "DamagedHelmet/glTF-Binary/DamagedHelmet.glb", 640, 480, 3),
    ("CesiumMan", "CesiumMan/glTF-Binary/CesiumMan.glb", 640, 480, 8),
    ("ABeautifulGame", "ABeautifulGame/glTF-Binary-KTX-ETC1S-Draco/ABeautifulGame.glb", 640, 480, 2),
]

NODE_BENCH_JS = r"""
import fs from "node:fs";
import zlib from "node:zlib";
import { performance } from "node:perf_hooks";

const wasmPath = process.argv[2];
const models = JSON.parse(process.argv[3]);
const wasmBytes = fs.readFileSync(wasmPath);
const rawBytes = wasmBytes.byteLength;
const gzipBytes = zlib.gzipSync(wasmBytes, { level: 9 }).byteLength;
const mod = new WebAssembly.Module(wasmBytes);
const imports = WebAssembly.Module.imports(mod);
if (imports.length !== 0) {
  throw new Error(`Expected 0 WASM imports, got ${imports.length}`);
}

const results = [];
for (const [name, fullPath] of models) {
  const glb = new Uint8Array(fs.readFileSync(fullPath));
  // Fresh WebAssembly.Instance per model for honest peak linear memory
  const inst = new WebAssembly.Instance(mod, {});
  const w = inst.exports;
  const alloc = (n) => {
    const p = w.blood_alloc(n, 16) >>> 0;
    if (!p) throw new Error(`blood_alloc(${n}) failed`);
    return p;
  };
  const free = (p, n) => { if (p && n) w.blood_free(p, n); };

  const inPtr = alloc(glb.byteLength);
  new Uint8Array(w.memory.buffer, inPtr, glb.byteLength).set(glb);
  const errPtr = alloc(1024);
  let outCap = 16 * 1024 * 1024;
  let outPtr = alloc(outCap);

  const t0 = performance.now();
  let rc = Number(w.viewer_pack_glb(inPtr, glb.byteLength, outPtr, outCap, errPtr, 1024));
  const memProbeMB = w.memory.buffer.byteLength / 1048576;
  let retried = false;
  if (rc < 0) {
    retried = true;
    free(outPtr, outCap);
    outCap = -rc;
    outPtr = alloc(outCap);
    rc = Number(w.viewer_pack_glb(inPtr, glb.byteLength, outPtr, outCap, errPtr, 1024));
  }
  const packMs = performance.now() - t0;
  if (rc <= 0) throw new Error(`viewer_pack_glb failed for ${name}: rc=${rc}`);
  const peakMemMB = w.memory.buffer.byteLength / 1048576;

  // Read node & joint counts from BSVN v2 quickly via small probe? Use generous fixed buffers for eval_pose
  const maxNodes = 256;
  const maxJoints = 64;
  const nmPtr = alloc(maxNodes * 16 * 4);
  const visPtr = alloc(maxNodes);
  const jmPtr = alloc(maxJoints * 16 * 4);

  // Measure viewer_eval_pose throughput (skip non-animated big meshes if slow)
  const evalIters = name === "CesiumMan" ? 50 : 10;
  // Warmup
  let prc = w.viewer_eval_pose(outPtr, rc, 0, 0.0, nmPtr, maxNodes * 16, visPtr, maxNodes, jmPtr, maxJoints * 16, errPtr, 1024);
  if (prc !== 0) throw new Error(`viewer_eval_pose warmup failed for ${name}: ${prc}`);
  const et0 = performance.now();
  for (let i = 0; i < evalIters; i++) {
    prc = w.viewer_eval_pose(outPtr, rc, 0, (i * 0.033) % 2.0, nmPtr, maxNodes * 16, visPtr, maxNodes, jmPtr, maxJoints * 16, errPtr, 1024);
    if (prc !== 0) throw new Error(`viewer_eval_pose failed for ${name}: ${prc}`);
  }
  const evalMs = (performance.now() - et0) / evalIters;

  free(jmPtr, maxJoints * 16 * 4);
  free(visPtr, maxNodes);
  free(nmPtr, maxNodes * 16 * 4);
  free(outPtr, outCap);
  free(errPtr, 1024);
  free(inPtr, glb.byteLength);

  results.push({
    model: name,
    in_bytes: glb.byteLength,
    packed_bytes: rc,
    retried,
    pack_ms: Number(packMs.toFixed(2)),
    probe_mem_mb: Number(memProbeMB.toFixed(2)),
    peak_wasm_mem_mb: Number(peakMemMB.toFixed(2)),
    eval_pose_ms: Number(evalMs.toFixed(3)),
    eval_pose_iters: evalIters,
  });
}

console.log(JSON.stringify({ raw_bytes: rawBytes, gzip_bytes: gzipBytes, imports: 0, models: results }));
"""


def run_cmd(cmd: list[str], cwd: str | None = None, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True, check=False)


def parse_kv(line: str) -> dict:
    out = {}
    for m in re.finditer(r"\b([a-z][a-z0-9_]*)=([-0-9.eE+a-z_]+)", line):
        k, v = m.group(1), m.group(2)
        if k == "frame_hash":
            out[k] = v
            continue
        try:
            out[k] = float(v) if ("." in v or "e" in v.lower()) else int(v)
        except ValueError:
            out[k] = v
    return out


def build_bench_cli(work_dir: str) -> str:
    ws_dir = os.path.join(work_dir, "bench_ws")
    os.makedirs(ws_dir, exist_ok=True)
    with open(os.path.join(ws_dir, "workspace.blood"), "w") as f:
        f.write('Workspace {\n    members: ["render", "bench"]\n}\n')
    ignore = shutil.ignore_patterns(".blood-cache", "target", "__pycache__", "*.pyc", "*.wasm", "*_bench.blood")
    shutil.copytree(os.path.join(REPO_ROOT, "render"), os.path.join(ws_dir, "render"), ignore=ignore)
    os.makedirs(os.path.join(ws_dir, "bench"), exist_ok=True)
    shutil.copy2(os.path.join(HERE, "package.blood"), os.path.join(ws_dir, "bench", "package.blood"))
    shutil.copy2(os.path.join(HERE, "main.blood"), os.path.join(ws_dir, "bench", "main.blood"))
    lock_src = os.path.join(REPO_ROOT, "package.lock")
    if os.path.exists(lock_src):
        shutil.copy2(lock_src, os.path.join(ws_dir, "package.lock"))
    fr = run_cmd(["blood", "pkg", "fetch"], cwd=ws_dir)
    if fr.returncode != 0:
        raise RuntimeError(f"blood pkg fetch failed: {fr.stderr or fr.stdout}")
    out_bin = os.path.join(work_dir, "viewer_bench_cli")
    br = run_cmd(["blood", "build", "--release", "-o", out_bin], cwd=os.path.join(ws_dir, "bench"))
    if br.returncode != 0 or not os.path.exists(out_bin):
        raise RuntimeError(f"bench build failed: {br.stderr or br.stdout}")
    return out_bin


def get_git_commit() -> str:
    r = run_cmd(["git", "-C", REPO_ROOT, "rev-parse", "HEAD"])
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description="blood-gltf-viewer benchmark suite (blood-bench-v1)")
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--wasm", default=os.path.join(REPO_ROOT, "web", "gltf_web_viewer.wasm"))
    ap.add_argument("--report", default="")
    ap.add_argument("--threads", default="1,2,4,8")
    args = ap.parse_args()

    models_dir = os.path.abspath(args.models_dir)
    wasm_path = os.path.abspath(args.wasm)
    threads = [int(x.strip()) for x in args.threads.split(",") if x.strip()]

    model_list = []
    for name, rel, w, h, iters in MODELS:
        full = os.path.join(models_dir, rel)
        if not os.path.exists(full):
            print(f"ERROR: missing model: {full}", file=sys.stderr)
            return 2
        model_list.append((name, full, w, h, iters))

    with tempfile.TemporaryDirectory(prefix="blood-viewer-bench-") as tmp:
        # 1. WASM artifact + Node.js V8 benchmark
        print("Running Node.js WASM benchmarks ...", flush=True)
        js_path = os.path.join(tmp, "node_bench.mjs")
        with open(js_path, "w") as f:
            f.write(NODE_BENCH_JS)
        nr = run_cmd(["node", js_path, wasm_path, json.dumps([[n, p] for n, p, *_ in model_list])])
        if nr.returncode != 0:
            print(f"ERROR: Node benchmark failed:\n{nr.stderr or nr.stdout}", file=sys.stderr)
            return 1
        wasm_data = json.loads(nr.stdout.strip())

        # 2. Verify WASM zero imports via conformance checker
        imp_r = run_cmd([sys.executable, os.path.join(REPO_ROOT, "conformance", "check_wasm_imports.py"), "--json", wasm_path])
        if imp_r.returncode != 0:
            print(f"ERROR: check_wasm_imports failed:\n{imp_r.stderr}", file=sys.stderr)
            return 1
        imp_info = json.loads(imp_r.stdout)

        # 3. Native CPU PBR raster scaling & BSVN pose/pack
        print("Building native viewer_bench_cli ...", flush=True)
        bench_bin = build_bench_cli(tmp)

        scaling = {}
        bsvn_native = {}
        for name, full, w, h, iters in model_list:
            seq_r = run_cmd([bench_bin, full, str(w), str(h), str(iters), "seq"])
            if seq_r.returncode != 0:
                raise RuntimeError(f"seq bench failed for {name}: {seq_r.stderr or seq_r.stdout}")
            seq_kv = parse_kv(seq_r.stdout.strip())
            seq_hash = seq_kv.get("frame_hash")
            if not seq_hash or "drawn" not in seq_kv or "culled" not in seq_kv:
                raise RuntimeError(f"seq bench missing frame_hash/drawn/culled on {name}: {seq_r.stdout!r}")
            entry = {"seq": seq_kv, "par": {}}
            for th in threads:
                env = dict(os.environ, BLOOD_THREADS=str(th))
                pr = run_cmd([bench_bin, full, str(w), str(h), str(iters), "par"], env=env)
                if pr.returncode != 0:
                    raise RuntimeError(f"par({th}T) bench failed for {name}: {pr.stderr or pr.stdout}")
                pkv = parse_kv(pr.stdout.strip())
                par_hash = pkv.get("frame_hash")
                if (
                    not par_hash
                    or par_hash != seq_hash
                    or pkv.get("drawn") != seq_kv.get("drawn")
                    or pkv.get("culled") != seq_kv.get("culled")
                ):
                    raise RuntimeError(f"par({th}T) full-frame mismatch vs seq on {name}: {pkv} vs {seq_kv}")
                pkv["speedup_vs_seq"] = round(seq_kv["ms_per_iter"] / pkv["ms_per_iter"], 3) if pkv["ms_per_iter"] > 0 else 0.0
                entry["par"][str(th)] = pkv
            scaling[name] = entry

            ur = run_cmd([bench_bin, full, str(w), str(h), "20", "unpack_pose"])
            if ur.returncode != 0:
                raise RuntimeError(f"unpack_pose bench failed for {name} (rc={ur.returncode}): {(ur.stdout + ur.stderr).strip()}")
            er = run_cmd([bench_bin, full, str(w), str(h), "50", "eval_pose"])
            if er.returncode != 0:
                raise RuntimeError(f"eval_pose bench failed for {name} (rc={er.returncode}): {(er.stdout + er.stderr).strip()}")
            bsvn_native[name] = {
                "unpack_pose": parse_kv(ur.stdout.strip()),
                "eval_pose": parse_kv(er.stdout.strip()),
            }

    blood_ver = run_cmd(["blood", "--version"]).stdout.strip().splitlines()[0]
    import_count = int(imp_info["import_count"])
    report = {
        "schema": "blood-bench-v1",
        "repo": "TON14/blood-gltf-viewer",
        "commit": get_git_commit(),
        "blood_version": blood_ver,
        "wasm": {
            "raw_bytes": imp_info["raw_bytes"],
            "gzip_bytes": imp_info["gzip_bytes"],
            "imports": import_count,
            "sections": imp_info["sections"],
            "node_v8": wasm_data["models"],
        },
        "native_raster_scaling": scaling,
        "native_bsvn": bsvn_native,
    }

    print(f"\n=== blood-gltf-viewer Benchmarks ({blood_ver}) ===")
    print(f"WASM: raw={imp_info['raw_bytes']} B, gzip-9={imp_info['gzip_bytes']} B, imports={import_count}")
    print("\nNode.js V8 WASM (fresh instance per model):")
    for m in wasm_data["models"]:
        print(
            f"  {m['model']:16s} packed={m['packed_bytes']/1048576:6.2f} MB  "
            f"pack={m['pack_ms']:6.1f} ms  probe_ram={m['probe_mem_mb']:5.1f} MB  "
            f"peak_ram={m['peak_wasm_mem_mb']:6.2f} MB  eval_pose={m['eval_pose_ms']:.3f} ms"
        )
    print("\nNative CPU PBR Raster Scaling (640x480, bit-exact par==seq):")
    for name, s in scaling.items():
        parts = [f"seq={s['seq']['ms_per_iter']:.2f}ms"]
        for th in threads:
            p = s["par"][str(th)]
            parts.append(f"{th}T={p['ms_per_iter']:.2f}ms ({p['speedup_vs_seq']:.2f}x)")
        print(f"  {name:16s} " + "  ".join(parts))

    if args.report:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
        with open(args.report, "w") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
        print(f"\nWrote {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

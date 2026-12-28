# blood-gltf-viewer

[![BloodPkg](https://bloodpkg.org/badge/ton14/blood-gltf-viewer.svg)](https://bloodpkg.org/pkg/ton14/blood-gltf-viewer/)

[![CI](https://github.com/TON14/blood-gltf-viewer/actions/workflows/ci.yml/badge.svg)](https://github.com/TON14/blood-gltf-viewer/actions/workflows/ci.yml)
[![Conformance](https://github.com/TON14/blood-gltf-viewer/actions/workflows/conformance.yml/badge.svg)](https://github.com/TON14/blood-gltf-viewer/actions/workflows/conformance.yml)
[![Benchmarks](https://github.com/TON14/blood-gltf-viewer/actions/workflows/benchmarks.yml/badge.svg)](https://github.com/TON14/blood-gltf-viewer/actions/workflows/benchmarks.yml)

100% pure-Blood asset/codec/IBL/animation core (`caps: []`, zero `unsafe`, zero FFI, **0 WASM imports**) with a thin zero-dependency **WebGL2 GPU** renderer (`GPU ↔ CPU` toggle) and a reference pure-Blood **parallel CPU PBR software rasterizer**.

**Live demo (GitHub Pages):** https://ton14.github.io/blood-gltf-viewer/ (drag & drop any `.glb` or `.gltf` + `.bin`/textures)

Built on:
- [`TON14/blood-gltf`](https://github.com/TON14/blood-gltf) (with pure-Blood [`TON14/blood-draco`](https://github.com/TON14/blood-draco) and [`TON14/blood-meshopt`](https://github.com/TON14/blood-meshopt))
- [`TON14/blood-hdr`](https://github.com/TON14/blood-hdr) (Radiance `.hdr` + `SH9` diffuse irradiance + GGX prefiltered specular IBL)
- [`TON14/blood-ktx`](https://github.com/TON14/blood-ktx) (`KHR_texture_basisu` KTX2 `UASTC+Zstd` and `ETC1S/BasisLZ`)
- Blood `0.0.25` first-party `math` and `image` packages

## Blood Language Features Demonstrated

- **Structured parallelism (`std.tasks.par_for_chunks_mut`)** — [`render/raster.blood`](render/raster.blood) partitions horizontal scanline bands with per-band binned opaque/blend lists across disjoint `BandBuf` slices (zero `Mutex`es, bit-exact `par == seq` verified by full-frame 64-bit FNV-1a hash over RGBA, depth bits, `drawn_tris`, and `culled_tris`).
- **Zero-double-buffer `BSVN` v2 packing & zero-copy atlas decoding** — [`render/pack.blood`](render/pack.blood) and [`render/scene.blood`](render/scene.blood) use `image.probe` + single exact `Vec.with_capacity` + `image.decode_into` and `pack_scene_into` (slashing `DamagedHelmet` peak WASM RAM by **54.3%** and `ABeautifulGame` by **36.7%**).
- **End-to-end pure-Blood morph targets & animation** — [`render/animate.blood`](render/animate.blood), [`web/main.blood`](web/main.blood), and [`web/gl_backend.js`](web/gl_backend.js) evaluate static & animated `AnimationPath.Weights` in pure Blood (`viewer_eval_morph_weights`) and blend `POSITION`/`NORMAL`/`TANGENT` deltas via `RGBA32F` morph textures in WebGL2 (with clean CPU fallback when `morphTargets.length > 32` or GL allocation fails).
- **Zero-allocation inner-loop verification (`@budget`) & property testing (`pkg/verify`)** — [`render/render_tests.blood`](render/render_tests.blood) enforces `@budget(max_heap_allocs: 0)` on `apply_morph_deltas`, `compute_skin_matrix`, `aces_tonemap`, and `env_brdf_approx`, plus `verify.property` `par == seq` fuzzing with positive controls across `.Opaque`, `.Mask`, and `.Blend`.
- **Built-in benchmarking (`blood bench`)** — [`render/render_bench.blood`](render/render_bench.blood) measures CPU PBR raster, pose evaluation, scene packing, and `BSVN` unpacking.
- **Strict static discipline** — `blood lint` (`0` findings), `blood lint --dead` (`0` library dead definitions), `caps: []` on both `render/` and `web/`.

## Verified Correctness

- `blood check`: `0` errors | `blood lint`: `0` findings | `blood lint --dead`: `0` library dead definitions (6 bench entrypoints in `render/render_bench.blood` only).
- `blood test` & `blood test --release`: **23 / 23 PASS** (`0` fail / skip / refuse).
- `web/gltf_web_viewer.wasm` (`wasm32-unknown-unknown --emit cdylib --release --opt z`): **`1,515,256 B` raw / `527,342 B` gzip (`-9`), `0` imports**, exports `viewer_eval_morph_weights`.
- `node --check web/gl_backend.js web/viewer.js`: PASS.
- `AnimatedMorphCube.glb` via live WASM `viewer_eval_morph_weights`: `t=0.0 → [0, 0]`, `t=0.8 → [0.5, 0]`, `t=1.6 → [1, 0]`.
- **Differential Conformance (`conformance/run.py` vs Blender 5.1.2 / Cycles & Khronos `glTF-Sample-Assets`):** **`38 / 38 PASS` (`0` failed, `0` skipped, `0` false accepts)** under tightened thresholds:
  - `wasm_imports`: `1 / 1` (`0` imports)
  - `wasm_smoke`: `21 / 21` (`17 / 18` Draco assets + `1` expected clean `EXT_texture_webp` rejection on `SunglassesKhronos` + `BoxTextured`, `DamagedHelmet`, `CesiumMan`)
  - `blender_oracle_v1`: `7 / 7` (`CesiumMan t=0.5` oracle frame-offset bug fixed: **`IoU 0.9177 → 0.9952`, `bbox_err 4 px → 0 px`, `2,057 / 2,057` px**)
  - `blender_oracle_v2`: `5 / 5` (pure-IBL `damaged_helmet_hdr` vs Cycles with `studio_lights_with_ibl = false`: **`luma_r +0.7585 → +0.8169`, `rgb_r +0.7866 → +0.8314`**)
  - `blender_oracle_v3`: `4 / 4` (`morph_primitives_draco` override removed, all v3 cases `>= 0.98` IoU: **`IoU 0.9052 → 0.9997`, `bbox_err 6 px → 2 px`**)
- **Live Browser Check (`127.0.0.1`, prior `c375d0b` build before `cf9692c` morph export):** `0` console / WebGL / shader / HTTP errors across `DamagedHelmet + hdr_sun_rle.hdr` (`GPU 1058×1080` & `CPU 480×360`, `201.8 MB WASM`), `MorphPrimitivesTest` (`GPU` & `CPU`, `19.2 MB WASM`), and animated `CesiumMan` (`GPU`, `30.3 MB WASM`).

## Verified Performance

### Parallel CPU PBR Rasterizer (`bench/run.py`, schema `blood-bench-v1`, `640×480`, full-frame 64-bit FNV-1a parity `par == seq`)

| Scene | `seq` | `1T` | `2T` | `4T` | `8T` | Speedup (`8T / seq`) | Peak WASM RAM (BEFORE → AFTER) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `DamagedHelmet.glb` | 59.35 ms | 59.51 ms | 32.71 ms | 20.86 ms | **15.69 ms** | **3.78×** | 438.6 → **200.6 MB (-54.3%)** |
| `CesiumMan.glb` | 7.24 ms | 7.18 ms | 4.85 ms | 3.34 ms | **2.62 ms** | **2.77×** | **29.6 MB** |
| `ABeautifulGame.glb` *(757k micro-tris)* | 134.20 ms | 132.37 ms | 246.12 ms | 239.36 ms | 245.19 ms | 0.55× *(geom-bound)* | 285.3 → **180.6 MB (-36.7%)** |

*(Note: `ABeautifulGame` at `640×480` draws 757,544 micro-triangles ≈ 0.2 px/tri and is dominated by sequential geometry setup / `309 MB` `PreparedTri` buffering, not fragment shading. `BoomBox` / `Lantern` / `WaterBottle` WASM peak dropped `306–311 MB → 180.6 MB`, `-42%`.)*

### `blood bench render --samples 10` (`BEFORE` → `AFTER`, Linux `x86_64`, Blood `0.0.25`)

| Benchmark | BEFORE | AFTER | Delta |
|---|---:|---:|---:|
| `bench_cpu_pbr_raster` | 3.50 ms | **3.14 ms** | **-10.1%** |
| `bench_eval_pose` | 4.73 µs | **4.18 µs** | **-11.6%** |
| `bench_pack_scene` | 70.40 µs | **61.37 µs** | **-12.8%** |
| `bench_unpack_scene_pose` | 7.77 µs | **7.03 µs** | **-9.5%** |

## Build, Test & Run Locally

```sh
blood check && blood lint && blood test && blood test --release
blood bench render --samples 10
blood build gltf-web-viewer --target wasm32-unknown-unknown --emit cdylib --release --opt z -o web/gltf_web_viewer.wasm
python3 conformance/run.py --fetch
python3 bench/run.py
python3 -m http.server 8765 --directory web
```

Workflows: [`.github/workflows/ci.yml`](.github/workflows/ci.yml), [`.github/workflows/conformance.yml`](.github/workflows/conformance.yml), [`.github/workflows/benchmarks.yml`](.github/workflows/benchmarks.yml).

## Scope & Limitations

- Offscreen single-sample `RGBA16F` linear FBO disables default-backbuffer MSAA while blending in linear space; fallback without float/half-float render targets draws directly to sRGB.
- `BLEND` pass sorts per primitive (center distance), not per triangle.
- `KHR_materials_transmission`, `KHR_materials_anisotropy`, `KHR_lights_punctual` shading, `EXT_texture_webp` (cleanly rejected on `SunglassesKhronos`), and `Lines`/`Points` primitives are not yet implemented.
- WebGL2 GPU mode supports up to `32` morph targets per primitive; meshes with `> 32` targets warn and fall back cleanly to the pure-Blood CPU rasterizer (which evaluates all targets).
- `ABeautifulGame` micro-triangle scenes are currently geometry-setup-bound in CPU parallel mode.
- The `cf9692c` `viewer_eval_morph_weights` export was verified in Node.js WASM and mock-WebGL2 tests rather than re-running a live browser tab after the R1 review patch.
- Native `desktop/` host via `pkg/ui` is deferred to a separate milestone.

## License

MIT

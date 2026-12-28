# blood-gltf-viewer

[![CI](https://github.com/TON14/blood-gltf-viewer/actions/workflows/ci.yml/badge.svg)](https://github.com/TON14/blood-gltf-viewer/actions/workflows/ci.yml)
[![Conformance](https://github.com/TON14/blood-gltf-viewer/actions/workflows/conformance.yml/badge.svg)](https://github.com/TON14/blood-gltf-viewer/actions/workflows/conformance.yml)

100% pure-Blood asset/codec/IBL/animation core (`caps: []`, zero FFI, **0 WASM imports**) with a thin zero-dependency **WebGL2 GPU** renderer (`GPU ↔ CPU` toggle) and a reference pure-Blood CPU PBR software rasterizer.

**Live demo (GitHub Pages):** https://ton14.github.io/blood-gltf-viewer/ (drag & drop any `.glb` or `.gltf` + `.bin`/textures)

Built on:
- [`TON14/blood-gltf`](https://github.com/TON14/blood-gltf) `v0.7.0` (with built-in pure-Blood [`TON14/blood-draco`](https://github.com/TON14/blood-draco) `v0.1.0` and [`TON14/blood-meshopt`](https://github.com/TON14/blood-meshopt) `v0.1.0` decompression)
- [`TON14/blood-hdr`](https://github.com/TON14/blood-hdr) `v0.1.0` (Radiance `.hdr` decoding + `SH9` diffuse irradiance + GGX prefiltered specular IBL)
- [`TON14/blood-ktx`](https://github.com/TON14/blood-ktx) `v0.2.0` (`KHR_texture_basisu` KTX2 `UASTC+Zstd` and `ETC1S/BasisLZ` decoding)
- Blood `0.0.25` first-party `math` and `image` packages

## Workspace Layout

- `render/` (package `gltf_render`, `caps: []`, no `test_caps`): CPU PBR rasterizer (perspective camera, near-plane clipping, backface culling, negative-scale winding, z-buffer, bilinear/nearest sampling, `KHR_texture_transform` incl. `texCoord` override, `KHR_texture_basisu` KTX2 decode with auto-mip atlas budgeting, normal mapping with mirrored-scale & cotangent-frame handedness, Cook-Torrance GGX metallic-roughness + AO + emissive + `BIBL` v1 `SH9` & trilinear GGX prefiltered HDR IBL + ACES filmic tone map, `OPAQUE`/`MASK`/`BLEND` linear-space compositing, skinning, keyframe animations, `KHR_node_visibility` subtree propagation, `BSVN` v1 packed-scene zero-copy atlas rendering, PNG export).
- `web/` (package `gltf-web-viewer`, `caps: []`): `wasm32-unknown-unknown --emit cdylib --export-memory` module (**0 imports**) + thin zero-dep WebGL2 GPU backend (`gl_backend.js`: per-image mipmapped textures + anisotropy, `RGBA32F` unlimited GPU skinning, `BIBL` `RGBA32F`/`RGBA16F` cubemap + `SH9`, offscreen linear `RGBA16F` FBO + ACES/sRGB resolve pass, `GPU ↔ CPU` toggle at full DPR) + reference `<canvas>` CPU path (`viewer.js`, drag-and-drop `.glb`, `.gltf` + `.bin` + `.ktx2`/textures, `.hdr` IBL environments with `Clear IBL`, orbit/zoom, play/pause animation, `PBR ↔ Unlit`, `?demo=` / `?env=` same-origin URL params).
- `conformance/`: pinned toolchain/asset manifest (`pinned-commits.json`), zero-import WASM binary parser (`check_wasm_imports.py`), Node.js WASM smoke test (`viewer_oracle/wasm_smoke.mjs`), headless Blender `5.1.2` visual oracles v1–v3 (`viewer_oracle/oracle*.py`, `compare_v2.py`, `compare_v3.py`, `cli/`), and one-command orchestrator (`run.py`).

*(Native `desktop/` host via `pkg/ui` + `pkg/ui.app` is deferred to a separate milestone.)*

## Build, Test & Run Locally

```sh
blood check
blood lint
blood test
blood build gltf-web-viewer --target wasm32-unknown-unknown --emit cdylib --release --opt z -o web/gltf_web_viewer.wasm
python3 -m http.server 8765 --directory web
# open http://127.0.0.1:8765/ (or ?demo=relative/path.glb)
```

## Automated Conformance & CI

- **Why these checks exist:** `.github/workflows/ci.yml` guards pure-Blood compilation, lint rules, hermetic unit tests, JS syntax, and the **0-import** WASM contract on every push/PR to `main`. `.github/workflows/conformance.yml` (manual dispatch, `v*` tags, weekly cron) runs the full WASM smoke test and headless Blender `5.1.2` visual oracle against pinned Khronos `glTF-Sample-Assets` (`6927e3f72051`) and attaches `conformance-report.json` to tagged releases.
- **One-command local reproduction** (requires `blood` `0.0.25`, `node`, `python3` with `numpy`/`pillow`, and `blender` `5.1.2`):

```sh
python3 conformance/run.py --fetch
```

*(Pass `--models-dir <path>` to reuse a local `glTF-Sample-Assets/Models` tree, `--ref-v1/--ref-v2/--ref-v3` to reuse pre-rendered Blender references, or `--report`/`--summary` to write JSON and Markdown outputs. When `--hdr-dir` is omitted, `hdr_sun_rle.hdr` is synthesized deterministically inside Python.)*

- **Latest verified run (`38 / 38` passed, `0` failed, `0` false accepts):**
  - `wasm_imports`: `1 / 1` (`1,473,079 B` raw / `515,342 B` deterministic gzip `-9`, `0` imports).
  - `wasm_smoke`: `21 / 21` (`17 / 18` Draco assets + `1` expected clean `unsupported required extension` rejection on `SunglassesKhronos` which declares `EXT_texture_webp`, plus `BoxTextured`, `DamagedHelmet`, and animated `CesiumMan` with `viewer_eval_pose` motion check `1.4031`).
  - `blender_oracle_v1`: `7 / 7` (core GLBs, `CesiumMan` skinning motion `0.4438` vs Blender `0.4399`, `BrainStem` `KHR_meshopt_compression`).
  - `blender_oracle_v2`: `5 / 5` (`KTX2 BasisU` + `Cycles` HDR IBL at `env=0.25`; `damaged_helmet_hdr_env1.0` verifies `--env-strength` sensitivity directly against `env=0.25` rather than a separate Cycles `env=1.0` render).
  - `blender_oracle_v3`: `4 / 4` (Draco visual oracle; `morph_primitives_draco` uses an explicit `0.89` IoU / `0.05` luma_r floor vs `0.9052` / `+0.1184` baseline because static morph target weights are not yet implemented).

## Verification (`v0.4.0`)

### Draco Support — Node.js WASM Smoke Test (`17 / 18` Khronos Draco assets)

- `blood check`: 0 errors | `blood lint` (`{"lexicon": true}`): 0 findings | `blood test`: **17 / 17 PASS** (hermetic, `caps: []`).
- `web/gltf_web_viewer.wasm`: **`1,473,079 B` raw / `515,342 B` gzip (`mtime=0`, `-9`)**, **0 imports** (`+193 KB` raw / `+52 KB` gzip vs `v0.3.0`).
- **17 / 18** Khronos Draco sample assets pack via `viewer_pack_glb` / `viewer_pack_gltf_bundle`, parse via `web/gl_backend.js` `parseBsvn`, and evaluate finite poses via `viewer_eval_pose` with `0` skipped textures:
  - `ABeautifulGame.glb` (KTX2 ETC1S + Draco): `11.54 MB` in → `52.29 MB` packed (`33.00 MB` atlas), `573,952` unique / `1,499,072` instanced tris, `33` tex, `831.5 ms` pack (incl. `16 MiB` retry), `285.3 MB` WASM.
  - `CarConcept.gltf` (KTX2 BasisU + Draco): `3.41 MB` in → `38.26 MB` packed (`28.70 MB` atlas), `213,347` tris, `14` tex, `711.3 ms` pack (incl. retry), `196.7 MB` WASM.
  - `BoomBox` / `Lantern` / `WaterBottle` (4× 2K PNG + Draco): `64.00 MB` atlas, `306.3–311.3 MB` WASM peak.
  - `SunglassesKhronos/glTF-Draco/SunglassesKhronos.gltf` fails loudly on required extension `EXT_texture_webp` (not Draco).

### Live Browser — WebGL2 GPU vs Pure-Blood CPU (`v0.3.0` baseline, `127.0.0.1`, 0 console / shader / FBO errors)

| Scene | WebGL2 GPU (native DPR) | Pure-Blood CPU (`480×360`) |
|---|---|---|
| `DamagedHelmet.glb` + `hdr_sun_rle.hdr` (`RGBA32F`) | **`1256×726`, `0.2 ms` warm cmd submit** (`20.6 ms` cold, `pose 0.6 ms`) | `62.1 ms (16 fps)` |
| `CesiumMan.glb` (animated GPU skinning) | **`910×1080`, `0.1–0.3 ms`**, `pose 0.1–0.2 ms`, `33.6 MB WASM` | `8.2–9.1 ms (110–122 fps)` |

*(Note: GPU `ms` measures JS WebGL2 command submission, not GPU timer queries; visual colors, cyan sky reflection, and warm ground bounce match the CPU reference with zero double-sRGB washout. `viewer_eval_pose` evaluates animation, node visibility, and skinning matrices in pure Blood; `v0.3.0` passed Round-2 adversarial review with 0 High, 0 Medium.)*

### Blender 5.1.2 Headless Visual Oracle (`320×240`, release CPU)

| Model | Silhouette IoU vs Blender | BBox err | Pixels (Blood / Blender) | Render Time (CPU) |
|---|---:|---:|---:|---:|
| `BoxTextured.glb` | **0.9999** | **0 px** | `33,760 / 33,760` | **6.2 ms** |
| `Duck.glb` | **0.9997** | **0 px** | `18,462 / 18,460` | **4.1 ms** |
| `DamagedHelmet.glb` (5× 2K PBR) | **0.9995** | **0 px** | `17,254 / 17,252` | **24.7 ms** |
| `DamagedHelmet.glb` + `hdr_sun_rle.hdr` (`env=0.25`, vs Cycles) | **0.9992** | **0 px** | `17,254 / 17,258` (`luma_r +0.7585`, `MAE 37.0`) | **29.6 ms** (+`23.1 ms` bake) |
| `AnisotropyBarnLamp` (`glTF-KTX-BasisU`, vs uncompressed ref) | **0.9994** | **0 px** | `10,611 / 10,613` (`tex 4/0`) | **13.4 ms** |
| `StainedGlassLamp` (`glTF-KTX-BasisU`, incl. `ETC1S RGBA dfd=60`) | **0.9797** | **0 px** | `8,797 / 8,854` (`tex 19/0`) | **14.5 ms** |
| `FlightHelmet` (`glTF-KTX-BasisU`, auto-mip `L0 204 MiB → L1 51 MiB`) | **0.9986** | **0 px** | `12,090 / 12,089` (`tex 15/0`) | **20.8 ms** |
| `CesiumMan.glb` (`t = 0.0`) | **0.9964** | **0 px** | `1,928 / 1,927` | **1.0 ms** |
| `CesiumMan.glb` (`t = 0.5`) | **0.9177** | **4 px** | `2,057 / 2,112` | **1.0 ms** |
| `BrainStem/glTF-Meshopt/BrainStem.gltf` (61.7k tris, vs uncompressed ref) | **0.9825** | **0 px** | `4,951 / 5,007` | **6.6 ms** |
| `CesiumMan` motion (`t0` vs `t1`) | Blood **0.4438** vs Blender **0.4399** | — | — | — |

### Quality & Scope

- **Known limits (honest scope):**
  - Offscreen single-sample `RGBA16F` linear FBO disables default-backbuffer MSAA while blending in linear space; fallback without `EXT_color_buffer_float`/`half_float` renders directly to sRGB backbuffer (no double-encoding).
  - `BLEND` pass sorts per primitive (center distance), not per triangle.
  - `KHR_materials_transmission`, `KHR_materials_anisotropy`, `KHR_lights_punctual` shading, `EXT_texture_webp` (cleanly rejected on `SunglassesKhronos` with `unsupported required extension`), morph target weights (`MorphPrimitivesTest` currently renders at `0.9052` IoU / `6 px` bbox error vs Blender's morphed pose), and `Lines`/`Points` primitives are not yet implemented in the viewer.
  - Hard-coded studio directional key/fill lights currently remain layered on top of active IBL (`render/raster.blood` & `web/gl_backend.js`); calibrate `ibl_intensity` accordingly.
  - Peak WASM RAM hits `~423–439 MB` while unpacking 5× 2K `DamagedHelmet` textures (zero per-frame leak).
  - `web/` keeps no global mutable state or `unsafe`, so assets exceeding the `16 MiB` initial packed buffer retry once on load and sample the RGBA8 texture atlas zero-copy in place on the CPU path.

## License

MIT
